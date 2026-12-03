import torch
from torch import nn

from .missing_positions import compute_position_presence


class InputEncoder(nn.Module):
    """
    Base class for input encoders.
    Each encoder processes a specific input type (e.g., labels, logits, feats).
    """

    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class IdentityEncoder(InputEncoder):
    def __init__(self, input_dim: int):
        super().__init__(output_dim=input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LabelEmbeddingEncoder(InputEncoder):
    """Embeds the base model's predicted class for each segment of the sequence.

    `num_embeddings` is the attribute's class count, with no extra row: the input is a
    prediction, so it is always in `[0, num_embeddings)`.

    Args:
        num_embeddings: Number of classes of the attribute.
        embedding_dim: Width of the embedding. Defaults to the original implementation's
            `max(num_embeddings, 4)`, which keeps a binary attribute from being squeezed
            into two dimensions.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int | None = None):
        embedding_dim = max(num_embeddings, 4) if embedding_dim is None else embedding_dim
        super().__init__(output_dim=embedding_dim)
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, S, 1) or (B, S) -> (B, S, E)
        if x.dim() == 3 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        return self.embedding(x.long())


class GeneralLSTMModel(nn.Module):
    """LSTM-based sequential enhancement model for temporal smoothing.

    Encodes multi-modal sequence inputs via modular input encoders, processes them through
    a multi-layer LSTM, and aggregates central-frame and sequence hidden representations
    to classify the segment at `classified_index`.

    Args:
        n_classes: Number of classes of the attribute.
        input_encoders: Mapping of input field names to `InputEncoder` modules.
        hidden_dim: LSTM hidden state dimension per direction.
        n_layers: Number of recurrent layers.
        bidirectional: If True, uses a bidirectional LSTM.
        classified_index: Position of the classified segment in the input sequence, where the
            local-context output is read, as `SeqEnhDataset` publishes it in
            `info.classified_index`. Defaults to the sequence midpoint, which is that position
            only for a window symmetric about the classified segment.
        allow_missing_positions: Whether positions of the input other than `classified_index` may
            be missing (see `missing_positions`), as `SeqEnhDataset` publishes it in
            `info.allow_missing_positions`. The encoded inputs of a missing position are zeros,
            and every position gets an extra input that is 1 if it is missing and 0 otherwise.
            Its weights act as a learned bias of the gates at missing positions, which a
            substituted learned input vector could only produce within the span of the input
            weights, of the input width, which is small for logits or classes. A complete input
            gives the same output as without this option, given the same other weights.
    """

    def __init__(
        self,
        n_classes: int,
        input_encoders: dict[str, InputEncoder],
        hidden_dim: int = 64,
        n_layers: int = 2,
        bidirectional: bool = True,
        classified_index: int | None = None,
        allow_missing_positions: bool = False,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.input_encoders = nn.ModuleDict(input_encoders)

        # Calculate total input dimension to LSTM
        self.total_input_dim = sum(enc.output_dim for enc in self.input_encoders.values())

        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        self.n_directions = 2 if bidirectional else 1
        self.classified_index = classified_index
        self.allow_missing_positions = allow_missing_positions

        self.lstm = nn.LSTM(
            # The missing-position input is the last one.
            input_size=self.total_input_dim + int(allow_missing_positions),
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # FC input dim = (num_directions * (num_layers + 1) * hidden_dim)
        # Reason:
        # - Global context: Flattened hidden states of all layers & directions from the LAST time step.
        #   PyTorch LSTM returns `hn` of shape (num_layers * num_directions, B, hidden_dim).
        #   We flatten this to (B, num_layers * num_directions * hidden_dim).
        # - Local context: Output at the time step of the classified segment.
        #   Shape (B, num_directions * hidden_dim).
        # Total = (num_layers * num_directions + num_directions) * hidden_dim
        #       = num_directions * (num_layers + 1) * hidden_dim

        fc_input_dim = self.n_directions * (self.n_layers + 1) * self.hidden_dim
        self.fc = nn.Linear(fc_input_dim, n_classes)

    def forward(self, inputs: "torch.Tensor | dict[str, torch.Tensor]") -> torch.Tensor:
        """
        Args:
            inputs: Dictionary mapping input type names (matching input_encoders keys) to
                    tensors shaped (B, S, ...). With a single input encoder, its tensor
                    can be passed directly instead of a one-entry dictionary; that is
                    what `SeqEnhDataset` provides for a single data source.

        Raises:
            ValueError: If the input has missing positions without `allow_missing_positions`,
                or at `classified_index`, or a position has NaN values but is not missing (see
                `missing_positions.compute_position_presence`).
        """
        if isinstance(inputs, torch.Tensor):
            if len(self.input_encoders) != 1:
                raise ValueError(
                    f"A single input tensor is ambiguous for {len(self.input_encoders)} input"
                    f" encoders ({sorted(self.input_encoders)}); pass a dictionary.")
            inputs = {next(iter(self.input_encoders)): inputs}

        if missing_keys := sorted(self.input_encoders.keys() - inputs.keys()):
            raise ValueError(f"Missing inputs for the encoders {missing_keys}.")
        # In the order of the encoder names, which fixes the order of the LSTM input features.
        inputs = {key: inputs[key] for key in sorted(self.input_encoders)}

        is_present = compute_position_presence(inputs)
        S = is_present.shape[1]
        classified_index = S // 2 if self.classified_index is None else self.classified_index
        input_has_missing_positions = not is_present.all()
        if input_has_missing_positions:
            if not self.allow_missing_positions:
                raise ValueError("The input has missing positions, whose values are all NaN, but"
                                 " the model has allow_missing_positions=False.")
            if not is_present[:, classified_index].all():
                raise ValueError(f"The classified position, {classified_index}, is missing.")

        # 1. Encode and concatenate inputs
        if input_has_missing_positions:
            # Before encoding, so that no NaN reaches the encoders or their gradients.
            inputs = {key: torch.where(x.isnan(), 0., x) for key, x in inputs.items()}
        # Shape: (B, S, Total_Input_Dim)
        concated_sequence = torch.cat(
            [self.input_encoders[key](x) for key, x in inputs.items()], dim=2)
        if self.allow_missing_positions:
            is_missing = ~is_present[:, :, None].to(concated_sequence.device)
            # Zeros also for the encoders whose output for a zero input is not zero, e.g. the
            # embedding of class 0.
            concated_sequence = torch.cat(
                [concated_sequence.masked_fill(is_missing, 0.),
                 is_missing.to(concated_sequence.dtype)], dim=2)

        B = concated_sequence.shape[0]

        # 2. LSTM Forward
        # output: (B, S, D * H_out)
        # hn: (D * num_layers, B, H_out)
        output, (hn, _) = self.lstm(concated_sequence)

        # 3. Aggregate Global Context (Hidden States)
        # Transpose hn to (B, D * num_layers, H_out) then flatten to (B, -1)
        # Original code: hn = hn.transpose(0, 1).contiguous().view(B, -1)
        hn = hn.transpose(0, 1).contiguous().view(B, -1)

        # 4. Aggregate Local Context (the classified segment's own output)
        classified_output = output[:, classified_index, :]

        # 5. Concatenate and Predict
        final_features = torch.cat([hn, classified_output], dim=1)
        logits = self.fc(final_features)

        return logits
