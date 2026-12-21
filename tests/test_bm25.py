import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.rag.tools.bm25 import LocalIndex, prepare_index, save_snapshot
from app.rag.tools.tokenizer import tokenize


class KiwiIndexTest(unittest.TestCase):
    def test_reload_and_scope_before_limit(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "index"
            rows = [
                (1, "central", "", "", "청년", "월세를 지원합니다"),
                (2, "regional", "서울", "강남구", "월세", "월세 월세 월세"),
                (3, "regional", "서울", "", "월세", "월세 지원"),
                (4, "regional", "부산", "", "월세", "월세 월세"),
            ]
            source = [(kind, str(i), title, sido, district, body, {}) for i, kind, sido, district, title, body in rows]
            save_snapshot(directory, prepare_index(source), [row[:4] for row in rows])
            index = LocalIndex(directory)
            terms = tokenize("월세가")
            self.assertIn("월세", terms)
            scope = dict(regional=True, sido="서울", sigungu="강서구", limit=2)
            self.assertEqual(set(index.search(terms, **scope)), {1, 3})
            scope.update(regional=False, limit=1)
            self.assertEqual(list(index.search(terms, **scope)), [1])
            self.assertFalse(index.search(["absent"], **scope))
            self.assertFalse(index.search([], **scope))

    def test_hybrid_combines_bm25_and_vector_ranks(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from app.rag.tools.hybrid import HybridWelfareSearch
        from app.schemas.intent import WelfareSlots

        db = MagicMock()
        conn = db.read.return_value.__enter__.return_value
        conn.scalar.side_effect = [True, True, "generation", 2]
        settings = SimpleNamespace(rag_search_mode="hybrid", embedding_model="test", reranker_model="")
        search = HybridWelfareSearch(db, settings)

        def row(i):
            return SimpleNamespace(id=i, payload={"serv_id": str(i), "serv_nm": str(i)},
                                   body="text", distance=0.1)

        keyword = MagicMock()
        keyword.all.return_value = [row(2), row(1)]
        vector = MagicMock()
        vector.all.return_value = [row(2), row(3)]
        conn.execute.side_effect = [keyword, None, None, vector]
        with patch("app.rag.tools.bm25.load_index") as load, patch.object(
            search, "_embed_query", return_value=[0.1, 0.2]
        ):
            load.return_value.search.return_value = {1: 1.0, 2: 0.5}
            result = search.search(WelfareSlots(), query="housing", limit=3)
        self.assertEqual([item["serv_id"] for item in result], ["2", "1", "3"])
        self.assertEqual(result[0]["retrieval"], "hybrid")
