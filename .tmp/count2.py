from contexts.shared.config import get_settings
from contexts.medical_qa.infrastructure.milvus_literature_repository import MilvusLiteratureRepository
s = get_settings()
repo = MilvusLiteratureRepository(s)
print("count:", repo.count())
