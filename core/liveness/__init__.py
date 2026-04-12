from .base_liveness import BaseLiveness, LivenessResult


def build_liveness_checker(backend: str, config: dict):
    backend = backend.lower()
    if backend == 'simple':
        from .simple_liveness import SimpleLiveness
        return SimpleLiveness(blur_threshold=config.get('blur_threshold', 100.0))
    else:
        raise ValueError(f"Unknown liveness backend: {backend}")
