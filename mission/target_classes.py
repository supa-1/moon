"""Class filtering for the dog-only approach; tracker IDs remain display-only."""


def allowed_classes(config):
    values = config.get('dog_approach', {}).get('target_class_ids')
    return tuple(values) if values is not None else (config['class_id'],)


def accepts_class(config, value):
    return type(value) is int and value in allowed_classes(config)
