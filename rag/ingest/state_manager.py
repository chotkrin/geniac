import csv
import logging
import json
from pathlib import Path
from typing import Callable

from ingest.types import Y 

logger = logging.getLogger(__name__)

# Manage which patents have been handled
class EmbeddingStateManager:
    def __init__(
            self,
            state_dir: Path,
            result_dir: Path,
            patent_filter: Callable[[str], bool],
        ):
        state_dir.mkdir(parents=True, exist_ok=True)

        self.patent_file = state_dir / "patent.json"
        self.state_file = state_dir / "state.json"
        self.index_file = state_dir / "index.json"

        self.result_dir = result_dir
        self.filter = patent_filter
        self.patent_list: list[str] = list()
        self.patent_path: dict[str, str] = dict()
        self.index: int = 0

    def _load_patent_file(self) -> dict[str, str]:
        with self.patent_file.open(mode='r', encoding='utf-8') as f:
            data: dict[str, str] = json.load(f)
        return data

    def _load_state_file(self) -> list[str]:
        with self.state_file.open(mode='r', encoding='utf-8') as f:
            data: list[str] = json.load(f)
        return data

    def _load_index_file(self) -> int:
        with self.index_file.open(mode='r', encoding='utf-8') as f:
            data: dict[str, int] = json.load(f)
        return data['index']
    
    def _save_patent(self):
        with self.patent_file.open(mode='w', encoding='utf-8') as f:
            json.dump(self.patent_path, f)

    def _save_state(self):
        with self.state_file.open(mode='w', encoding='utf-8') as f:
            json.dump(self.patent_list, f)
        
    def _save_index(self, index: int):
        with self.index_file.open(mode='w', encoding='utf-8') as f:
            json.dump({
                'index': index,
            }, f)

    def find_path(self, patent: str) -> str | None:
        return self.patent_path.get(patent)
        
    def load_state(self) -> list[str]:
        if not self.patent_file.exists():
            for path in self.result_dir.glob('*/*/*'):
                if not path.is_dir() or self.filter(path.name): 
                    continue
                patent_id = path.name
                text_path = path / "text.txt"
                if not text_path.exists() or not text_path.is_file():
                    logger.warning(f"invalid {text_path}")
                    continue
                self.patent_path[patent_id] = str(path)
                self.patent_list.append(patent_id)
            self.index = 0
            self._save_patent()
            self._save_state()
            self._save_index(0)
        else:
            self.patent_path = self._load_patent_file()
            self.patent_list = self._load_state_file()
            self.index = self._load_index_file()
        
        return self.patent_list[self.index:]
    
    def save_state(self, new_index: int):
        self._save_index(self.index + new_index)

