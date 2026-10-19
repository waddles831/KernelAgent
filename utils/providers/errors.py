"""Identify transport/service errors without confusing kernel test timeouts."""

def is_infrastructure_error(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ in {
            'APITimeoutError', 'APIConnectionError', 'AuthenticationError',
            'PermissionDeniedError', 'RateLimitError', 'InternalServerError',
        }:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def exception_types(exc):
    chain, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        chain.append(type(exc).__name__)
        exc = exc.__cause__ or exc.__context__
    return chain
