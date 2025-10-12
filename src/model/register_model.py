import json
import mlflow
import logging
from mlflow.tracking import MlflowClient

# -------------------------------
# MLflow Tracking Setup
# -------------------------------
mlflow.set_tracking_uri("http://52.6.103.137:5000/")

# Logging configuration
logger = logging.getLogger("model_registration")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

file_handler = logging.FileHandler("model_registration_errors.log")
file_handler.setLevel(logging.ERROR)

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


# -------------------------------
# Helper Functions
# -------------------------------
def load_model_info(file_path: str) -> dict:
    """Load model info from experiment_info.json."""
    try:
        with open(file_path, "r") as file:
            model_info = json.load(file)
        logger.debug("Model info loaded from %s", file_path)
        return model_info
    except Exception as e:
        logger.error("Failed to load model info: %s", e)
        raise


def register_model(model_name: str, model_info: dict):
    """Register the model and assign alias 'staging'."""
    try:
        # Construct model URI from run ID
        artifact_path = "lgbm_model"
        model_uri = f"runs:/{model_info['run_id']}/{artifact_path}"

        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)
        logger.info(f"✅ Registered new version {model_version.version} of model '{model_name}'")

        # Assign alias 'staging' (modern replacement for stages)
        client = MlflowClient()
        client.set_registered_model_alias(model_name, "staging", model_version.version)

        logger.info(f"✅ Assigned alias 'staging' to version {model_version.version}")

    except Exception as e:
        logger.error("Error during model registration: %s", e)
        raise


# -------------------------------
# Main Execution
# -------------------------------
def main():
    try:
        model_info_path = "experiment_info.json"
        model_info = load_model_info(model_info_path)
        model_name = "yt_chrome_plugin_model"
        register_model(model_name, model_info)
    except Exception as e:
        logger.error("Failed to complete model registration process: %s", e)
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
