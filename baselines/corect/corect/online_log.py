try:
    from comet_ml import Experiment
except ImportError:  # comet_ml is only needed with --log_in_comet
    class Experiment:
        def __init__(self, *args, **kwargs):
            raise ImportError("comet_ml is required for --log_in_comet (pip install comet_ml)")

class Singleton(type):
    _instances = {}
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]

class Logger(Experiment, metaclass=Singleton):
    pass
