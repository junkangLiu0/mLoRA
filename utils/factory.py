"""Model registration for the standalone mLoRA release."""


def get_model(model_name, args):
    if model_name.lower().replace('-', '').replace('_', '') != 'mlora':
        raise ValueError(f'Unknown model: {model_name}')
    from methods.mlora import Learner

    return Learner(args)
