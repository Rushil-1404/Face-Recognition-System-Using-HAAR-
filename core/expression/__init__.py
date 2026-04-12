from .base_expression import BaseExpression, ExpressionResult


def build_expression_analyzer(backend: str, config: dict):
    backend = backend.lower()
    if backend == 'fer':
        from .fer_expression import FERExpressionAnalyzer
        return FERExpressionAnalyzer()
    elif backend == 'deepface':
        from .deepface_expression import DeepFaceExpressionAnalyzer
        return DeepFaceExpressionAnalyzer()
    else:
        raise ValueError(f"Unknown expression backend: {backend}")
