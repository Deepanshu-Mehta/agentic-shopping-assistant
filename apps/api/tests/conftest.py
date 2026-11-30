import os

# keep test runs out of LangSmith (load_dotenv in api.core.config doesn't override variables already set)
os.environ["LANGSMITH_TRACING"] = "false"
