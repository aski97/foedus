"""
Checks that the parties of a federation can train together. Over a network each party builds its model and its
settings from its own code, so they can differ by mistake: averaging different models is meaningless, even when their
weights have the same shapes, while clients with different training settings are legitimate but must not go unnoticed.
"""
from tensorflow import keras

from .messages import client_sort_key

_MAX_DIFFERENCES = 5
_MISSING = '(missing)'


def _flatten(value, path: tuple = ()) -> dict:
    """Nested dictionaries and lists as {'layers.1.units': 8, ...}."""
    if isinstance(value, dict) and value:
        items = value.items()
    elif isinstance(value, (list, tuple)) and value:
        items = enumerate(value)
    else:
        return {'.'.join(path): value if isinstance(value, (bool, int, float, str, type(None))) else str(value)}
    flat = {}
    for key, item in items:
        # 'config' only wraps the settings of a Keras object: without it the paths are easier to read
        flat.update(_flatten(item, path if key == 'config' else (*path, str(key))))
    return flat


def describe_model(model: keras.Model) -> dict:
    """
    Architecture of the model as {path: value}, equal for models built in the same way. The names of the layers are
    replaced by their position, because Keras gives different ones (dense, dense_1, ...) every time a model is built.
    """
    try:
        config = model.get_config()
    except NotImplementedError:  # subclassed model without get_config
        config = {}
    if 'layers' not in config:  # subclassed model: Keras does not know its layers
        return _flatten({'class_name': type(model).__name__, 'weights': [tuple(w.shape) for w in model.weights]})

    positions = {}

    def collect(layers):
        for layer in layers:
            positions.setdefault(layer['config'].get('name'), f'layer {len(positions)}')
            collect(layer['config'].get('layers', []))

    def without_names(value, references_layers=False):
        if isinstance(value, dict):
            return {key: without_names(item, key in ('keras_history', 'input_layers', 'output_layers'))
                    for key, item in value.items()
                    if key not in ('module', 'registered_name') and not (key == 'name' and item in positions)}
        if isinstance(value, (list, tuple)):
            return [without_names(item, references_layers) for item in value]
        return positions.get(value, value) if references_layers and isinstance(value, str) else value

    collect(config['layers'])
    return _flatten(without_names({key: item for key, item in config.items() if key != 'name'}))


def check_same_model(client_model: dict, server_model: dict, client_id) -> None:
    """Raise a ValueError that lists the differences if the two descriptions (describe_model) are not equal."""
    paths = [path for path in {**server_model, **client_model}
             if client_model.get(path, _MISSING) != server_model.get(path, _MISSING)]
    if not paths:
        return
    lines = [f"  {path}: {client_model.get(path, _MISSING)}, the server has {server_model.get(path, _MISSING)}"
             for path in paths[:_MAX_DIFFERENCES]]
    if len(paths) > _MAX_DIFFERENCES:
        lines.append(f"  ... and {len(paths) - _MAX_DIFFERENCES} more differences")
    raise ValueError(f"The model of client {client_id} is different from the server's:\n" + '\n'.join(lines))


def different_settings(settings: dict, server_settings: dict | None = None) -> list[str]:
    """
    Settings that are not the same for all the clients, one line each.
    :param settings: {client_id: TrainingConfig.settings()}
    :param server_settings: the settings in the server's RunConfig, if it has one, compared with the clients' ones
    """
    flat = {client_id: _flatten(settings[client_id]) for client_id in sorted(settings, key=client_sort_key)}
    server = _flatten(server_settings) if server_settings else None
    lines, changed = [], set()
    for path in dict.fromkeys(path for party in [*flat.values(), server or {}] for path in party):
        clients_by_value = {}
        for client_id, client in flat.items():
            clients_by_value.setdefault(client.get(path, _MISSING), []).append(str(client_id))
        owners = {value: f"client {', '.join(ids)}" for value, ids in clients_by_value.items()}
        if server is not None:
            value = server.get(path, _MISSING)
            owners[value] = f"{owners[value]} and the server" if value in owners else "the server"
        # the parameters of different optimizers (or losses) are not comparable: their names are enough
        if len(owners) == 1 or path.split('.')[0].removesuffix('_params') in changed:
            continue
        changed.add(path)
        lines.append(f"{path.replace('_params.', ' ')}: " + ', '.join(
            f"{value} ({owner})" for value, owner in owners.items()))
    return lines
