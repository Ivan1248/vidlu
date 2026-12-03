"""Configurations of sequential enhancement: which attributes get a model, of which size, on
which inputs, and with which trainer."""

import dataclasses as dc
import typing as T

from .dataset import DEFAULT_CONTEXT_OFFSETS, INPUT_TYPES


@dc.dataclass(frozen=True)
class LSTMOptions:
    """The model of one attribute.

    Attributes:
        input_types: The base-model outputs that the sequence carries, of `INPUT_TYPES`.
        hidden_dim: Hidden state size of each LSTM direction.
        num_layers: Number of LSTM layers.
    """

    input_types: tuple[str, ...]
    hidden_dim: int
    num_layers: int

    def __post_init__(self):
        if unknown := [t for t in self.input_types if t not in INPUT_TYPES]:
            raise ValueError(f"Unknown input types {unknown}; known: {list(INPUT_TYPES)}.")
        if len(self.input_types) == 0:
            raise ValueError("At least one input type is required.")


@dc.dataclass(frozen=True)
class SeqEnhConfiguration:
    """What defines the sequential-enhancement models of a base model.

    Attributes:
        name: Identifies the configuration in file names.
        lstm_trainer: Trainer factory string of the per-attribute experiments.
        lstm_options: The model of the attributes without an entry in
            `attribute_to_lstm_options`. None if every attribute has an entry.
        attributes: Names of the attributes that get a model. None means the attributes that
            the base model is evaluated on.
        attribute_to_lstm_options: Attribute name -> its model.
        context_offsets: Offsets of the window around the classified segment, in segments
            along the road.
        allow_missing_positions: Whether the windows may have missing positions, so that every
            segment with outputs of the base model is an example (see `make_seq_enh_data`).
    """

    name: str
    lstm_trainer: str
    lstm_options: LSTMOptions | None = None
    attributes: tuple[str, ...] | None = None
    attribute_to_lstm_options: T.Mapping[str, LSTMOptions] = dc.field(default_factory=dict)
    context_offsets: tuple[int, ...] = DEFAULT_CONTEXT_OFFSETS
    allow_missing_positions: bool = False

    def __post_init__(self):
        if self.attributes is not None:
            if unlisted := [a for a in self.attribute_to_lstm_options if a not in self.attributes]:
                raise ValueError(f"The attributes {unlisted} have LSTM options but are not among"
                                 f" the attributes of the configuration {self.name!r}.")
        if self.lstm_options is None and (
                self.attributes is None
                or any(a not in self.attribute_to_lstm_options for a in self.attributes)):
            raise ValueError(f"The configuration {self.name!r} has no LSTM options for the"
                             f" attributes without their own entry.")

    def get_lstm_options(self, attribute: str) -> LSTMOptions:
        """Returns the model of the attribute with the name `attribute`."""
        return self.attribute_to_lstm_options.get(attribute, self.lstm_options)


def with_missing_positions(configuration: SeqEnhConfiguration) -> SeqEnhConfiguration:
    """Returns `configuration` with missing positions allowed and `_missing_positions` appended to
    its name.

    Raises:
        ValueError: If `configuration` already allows missing positions.
    """
    if configuration.allow_missing_positions:
        raise ValueError(f"The configuration {configuration.name!r} already allows missing"
                         f" positions.")
    return dc.replace(configuration, name=f"{configuration.name}_missing_positions",
                      allow_missing_positions=True)


# The configuration in the code of Kačan et al. ####################################################

# From `seq_enh.py:506-611` of https://github.com/mkacan/irap_gaim at commit e8aabad ("Added
# sequential enhancement"): `model_size_to_lstm_hyperparams`, `attribute_to_lstm_hyperparams` and
# `attribute_to_input_type_subset`, with the attributes in the order of that file.
_SMALL, _MEDIUM, _LARGE = (16, 2), (64, 3), (128, 4)  # (hidden_dim, num_layers)
_KACAN_CODE_ATTRIBUTE_TO_LSTM_SIZE = {
    "Bicycle observed flow": _LARGE,
    "Pedestrian observed flow across the road": _MEDIUM,
    "Pedestrian observed flow along the road driver-side": _LARGE,
    "Pedestrian observed flow along the road passenger-side": _LARGE,
    "Speed management / traffic calming": _LARGE,
    "Number of lanes": _LARGE,
    "Lane width": _LARGE,
    "Curvature": _LARGE,
    "Quality of curve": _MEDIUM,
    "Upgrade cost": _MEDIUM,
    "Median Type": _MEDIUM,
    "Skid resistance / grip": _LARGE,
    "Road condition": _SMALL,
    "Vehicle parking": _LARGE,
    "Grade": _LARGE,
    "Roadworks": _LARGE,
    "Sight distance": _SMALL,
    "Delineation": _LARGE,
    "Street lighting": _SMALL,
    "Service road": _LARGE,
    "Roadside severity - driver-side distance": _LARGE,
    "Roadside severity - driver-side object": _LARGE,
    "Roadside severity - passenger-side distance": _SMALL,
    "Roadside severity - passenger-side object": _LARGE,
    "Paved shoulder - driver-side": _MEDIUM,
    "Paved shoulder - passenger-side": _MEDIUM,
    "Intersection type": _LARGE,
    "Intersection channelisation": _MEDIUM,
    "Intersection quality": _LARGE,
    "Property access points": _LARGE,
    "Land use - driver-side": _MEDIUM,
    "Land use - passenger-side": _LARGE,
    "Area type": _SMALL,
    "Pedestrian crossing - inspected road": _LARGE,
    "Pedestrian crossing quality": _MEDIUM,
    "Pedestrian crossing - side road": _LARGE,
    "Sidewalk - driver-side": _MEDIUM,
    "Sidewalk - passanger-side": _LARGE,
    "Bicycle facility": _LARGE,
    "School zone warning": _LARGE,
    "School zone crossing supervisor": _LARGE,
}
# The other attributes also get the features.
_KACAN_CODE_ATTRIBUTES_WITHOUT_FEATS = frozenset({
    "Upgrade cost",
    "Median Type",
    "Street lighting",
    "Land use - driver-side",
    "Pedestrian crossing - inspected road",
})

_KACAN_CODE_ATTRIBUTE_TO_LSTM_OPTIONS = {
    attribute: LSTMOptions(
        input_types=(("logits", "labels") if attribute in _KACAN_CODE_ATTRIBUTES_WITHOUT_FEATS
                     else ("feats", "logits", "labels")),
        hidden_dim=hidden_dim, num_layers=num_layers)
    for attribute, (hidden_dim, num_layers) in _KACAN_CODE_ATTRIBUTE_TO_LSTM_SIZE.items()}

# The configuration of the code, on its 41 attributes.
KACAN_CODE_41_SEQ_ENH = SeqEnhConfiguration(
    name="kacan_code",
    lstm_trainer="irap_gaim.seq_enh_lstm_kacan_code_trainer",
    attributes=tuple(_KACAN_CODE_ATTRIBUTE_TO_LSTM_SIZE),
    attribute_to_lstm_options=_KACAN_CODE_ATTRIBUTE_TO_LSTM_OPTIONS)

# The configuration of the code on the 43 attributes of the paper. The two attributes that the
# code lacks get its most common model: 128×4 (26 of its 41 attributes) with the features (36 of
# 41). The other attributes have the models of `KACAN_CODE_41_SEQ_ENH`, and an LSTM experiment
# does not depend on the configuration, so their trained LSTMs are shared with it.
_KACAN_CODE_MOST_COMMON_LSTM_OPTIONS = LSTMOptions(
    input_types=("feats", "logits", "labels"), hidden_dim=128, num_layers=4)
_ATTRIBUTES_MISSING_FROM_KACAN_CODE = ("Carriageway label", "Motorcycle observed flow")

KACAN_CODE_SEQ_ENH = SeqEnhConfiguration(
    name="kacan_code_43",
    lstm_trainer=KACAN_CODE_41_SEQ_ENH.lstm_trainer,
    attributes=(*KACAN_CODE_41_SEQ_ENH.attributes, *_ATTRIBUTES_MISSING_FROM_KACAN_CODE),
    attribute_to_lstm_options={
        **_KACAN_CODE_ATTRIBUTE_TO_LSTM_OPTIONS,
        **{a: _KACAN_CODE_MOST_COMMON_LSTM_OPTIONS for a in _ATTRIBUTES_MISSING_FROM_KACAN_CODE}})

# The configuration in the paper of Kačan et al. ###################################################

# "Dynamic Loss Balancing and Sequential Enhancement for Road-Safety Assessment and Traffic Scene
# Classification" (https://arxiv.org/abs/2211.04165v2): the same model for every attribute, on
# the logits and the predicted class.
KACAN_PAPER_SEQ_ENH = SeqEnhConfiguration(
    name="kacan_paper",
    lstm_trainer="irap_gaim.seq_enh_lstm_kacan_paper_trainer",
    lstm_options=LSTMOptions(input_types=("logits", "labels"), hidden_dim=128, num_layers=4))
