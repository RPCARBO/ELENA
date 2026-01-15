import warnings
from joblib.externals.loky.backend.resource_tracker import ResourceTracker
import nltk

# Patch resourcetracker warning
def patch_resource_tracker():
    warnings.filterwarnings("ignore", category=UserWarning, module="resource_tracker")
    warnings.filterwarnings("ignore", category=ResourceWarning)

    def _patched_del(self):
        try:
            if self._fd is not None:
                self.send(0)
        except AttributeError:
            pass
    ResourceTracker.__del__ = _patched_del

# Download necessary NLTK resources
def download_nltk_resources():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
