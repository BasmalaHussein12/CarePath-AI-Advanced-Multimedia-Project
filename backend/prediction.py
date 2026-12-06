
from pathlib import Path
import sys

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.predict import predict_cluster


def get_user_cluster(user_features):
    """
    Receive structured user features and predict their cluster.
    """

    try:
        result = predict_cluster(user_features)

        return {
            "success": True,
            "cluster": result["cluster"]
        }

    except (TypeError, ValueError, FileNotFoundError) as error:
        return {
            "success": False,
            "message": str(error)
        }
