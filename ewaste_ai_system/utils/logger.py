"""
Logging module for E-Waste AI System.
Provides structured logging with MLflow integration.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json
import functools
import time

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured log output."""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def __init__(self, use_colors: bool = True, include_timestamp: bool = True):
        self.use_colors = use_colors
        self.include_timestamp = include_timestamp
        super().__init__()
    
    def format(self, record: logging.LogRecord) -> str:
        # Build structured message
        parts = []
        
        if self.include_timestamp:
            timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
            parts.append(f"[{timestamp}]")
        
        level = record.levelname
        if self.use_colors and sys.stdout.isatty():
            level = f"{self.COLORS.get(level, '')}{level}{self.COLORS['RESET']}"
        parts.append(f"[{level}]")
        
        parts.append(f"[{record.name}]")
        parts.append(record.getMessage())
        
        # Add extra fields if present
        if hasattr(record, 'extra_fields') and record.extra_fields:
            extra = json.dumps(record.extra_fields, default=str)
            parts.append(f"| {extra}")
        
        # Add exception info if present
        if record.exc_info:
            parts.append(f"\n{self.formatException(record.exc_info)}")
        
        return ' '.join(parts)


class MetricsLogger:
    """Logger for experiment metrics with MLflow integration."""
    
    def __init__(self, experiment_name: str, tracking_uri: Optional[str] = None):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.run_id: Optional[str] = None
        self._metrics_buffer: Dict[str, list] = {}
        
        if MLFLOW_AVAILABLE and tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
    
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict] = None) -> str:
        """Start a new experiment run."""
        if MLFLOW_AVAILABLE:
            run = mlflow.start_run(run_name=run_name, tags=tags)
            self.run_id = run.info.run_id
            return self.run_id
        return f"local_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def end_run(self) -> None:
        """End the current run."""
        if MLFLOW_AVAILABLE and self.run_id:
            mlflow.end_run()
            self.run_id = None
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log hyperparameters."""
        if MLFLOW_AVAILABLE:
            # Flatten nested dicts
            flat_params = self._flatten_dict(params)
            # MLflow has 500 char limit for param values
            for k, v in flat_params.items():
                str_val = str(v)[:500]
                mlflow.log_param(k, str_val)
    
    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a single metric."""
        if MLFLOW_AVAILABLE:
            mlflow.log_metric(key, value, step=step)
        
        # Buffer for local aggregation
        if key not in self._metrics_buffer:
            self._metrics_buffer[key] = []
        self._metrics_buffer[key].append((step, value))
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple metrics."""
        for key, value in metrics.items():
            self.log_metric(key, value, step)
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log a file or directory as an artifact."""
        if MLFLOW_AVAILABLE:
            mlflow.log_artifact(local_path, artifact_path)
    
    def log_figure(self, figure, artifact_name: str) -> None:
        """Log a matplotlib figure."""
        if MLFLOW_AVAILABLE:
            mlflow.log_figure(figure, artifact_name)
    
    def log_model(self, model, artifact_path: str, **kwargs) -> None:
        """Log a PyTorch model."""
        if MLFLOW_AVAILABLE:
            mlflow.pytorch.log_model(model, artifact_path, **kwargs)
    
    def get_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for buffered metrics."""
        summary = {}
        for key, values in self._metrics_buffer.items():
            vals = [v for _, v in values]
            summary[key] = {
                'min': min(vals),
                'max': max(vals),
                'mean': sum(vals) / len(vals),
                'last': vals[-1],
                'count': len(vals)
            }
        return summary
    
    @staticmethod
    def _flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(MetricsLogger._flatten_dict(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)


class Logger:
    """Main logger class with structured logging and metrics support."""
    
    _instances: Dict[str, 'Logger'] = {}
    
    def __new__(cls, name: str, *args, **kwargs):
        if name not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[name] = instance
        return cls._instances[name]
    
    def __init__(
        self,
        name: str,
        level: int = logging.INFO,
        log_dir: Optional[Path] = None,
        use_colors: bool = True,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None
    ):
        if hasattr(self, '_initialized'):
            return
        
        self.name = name
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.handlers = []  # Clear existing handlers
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(StructuredFormatter(use_colors=use_colors))
        self._logger.addHandler(console_handler)
        
        # File handler
        if log_dir:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(StructuredFormatter(use_colors=False))
            self._logger.addHandler(file_handler)
        
        # Metrics logger
        self.metrics: Optional[MetricsLogger] = None
        if experiment_name:
            self.metrics = MetricsLogger(experiment_name, tracking_uri)
        
        self._initialized = True
    
    def _log(self, level: int, msg: str, extra_fields: Optional[Dict] = None) -> None:
        """Internal log method with extra fields support."""
        record = self._logger.makeRecord(
            self.name, level, "", 0, msg, (), None
        )
        if extra_fields:
            record.extra_fields = extra_fields
        self._logger.handle(record)
    
    def debug(self, msg: str, **kwargs) -> None:
        self._log(logging.DEBUG, msg, kwargs if kwargs else None)
    
    def info(self, msg: str, **kwargs) -> None:
        self._log(logging.INFO, msg, kwargs if kwargs else None)
    
    def warning(self, msg: str, **kwargs) -> None:
        self._log(logging.WARNING, msg, kwargs if kwargs else None)
    
    def error(self, msg: str, **kwargs) -> None:
        self._log(logging.ERROR, msg, kwargs if kwargs else None)
    
    def critical(self, msg: str, **kwargs) -> None:
        self._log(logging.CRITICAL, msg, kwargs if kwargs else None)
    
    def exception(self, msg: str, **kwargs) -> None:
        self._logger.exception(msg)


def get_logger(
    name: str = "ewaste",
    level: int = logging.INFO,
    log_dir: Optional[Path] = None,
    experiment_name: Optional[str] = None
) -> Logger:
    """Factory function for getting logger instances."""
    return Logger(
        name=name,
        level=level,
        log_dir=log_dir,
        experiment_name=experiment_name
    )


def log_execution_time(logger: Optional[Logger] = None):
    """Decorator to log function execution time."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            
            log = logger or get_logger()
            log.debug(f"{func.__name__} completed", execution_time=f"{elapsed:.4f}s")
            
            return result
        return wrapper
    return decorator


def log_exceptions(logger: Optional[Logger] = None, reraise: bool = True):
    """Decorator to log exceptions."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                log = logger or get_logger()
                log.exception(f"Exception in {func.__name__}: {e}")
                if reraise:
                    raise
        return wrapper
    return decorator
