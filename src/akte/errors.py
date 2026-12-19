class VaultError(Exception):
    """A problem the user can fix. The CLI prints the message without a traceback."""


class RunNotFound(VaultError):
    """No run matches the given id, alias or prefix."""
