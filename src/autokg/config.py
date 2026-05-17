from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    data_dir: Path = Field(default=Path("data/local"))
    prompt_path: Path = Field(default=Path("extraction_prompt.md"))
    pubmed_email: str | None = None
    pubmed_tool: str = "autokg"
    extraction_model: str = "demo-extractor"
    answer_model: str = "template-answerer"
    max_pubmed_results: int = 20

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "autokg.duckdb"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"
