FROM python:3.12-slim
COPY wheels /wheels
RUN pip install --no-index --find-links=/wheels 'pydantic>=2.11,<3' loguru docstring-parser typing-extensions python-dotenv numpy pandas tenacity deepdiff addict PyYAML toml requests 'litellm>=1.80.15,<1.82.7' rank-bm25
CMD ["/bin/sh", "-c", "while :; do sleep 3600; done"]
