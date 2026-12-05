"""Single-detection review semantics, using an isolated temporary database."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app.api.people import ReviewFacesRequest, review_faces
from app.models.database import Database


class FaceReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Database(Path(self.temp.name) / "review.db")
        with self.db.connect() as conn:
            conn.execute("INSERT INTO cluster(name,kind,review_status) VALUES('Alice','user','confirmed')")
            conn.execute("INSERT INTO cluster(name,kind) VALUES('Bob','user')")
            conn.execute("INSERT INTO media(path,type,source) VALUES('temporary.jpg','image','local')")
            for person in (1, 1, 2):
                conn.execute("INSERT INTO face(media_id,bbox,cluster_id,is_user_labeled) VALUES(1,'[]',?,0)", (person,))
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=self.db)))
        self.backup = patch("app.api.people.backup_before_mutation", return_value={})
        self.invalidate = patch("app.api.people._invalidate_person_caches")
        self.backup.start()
        self.invalidate.start()
        self.addCleanup(self.backup.stop)
        self.addCleanup(self.invalidate.stop)

    def review(self, status, ids=None):
        return review_faces(self.request, ReviewFacesRequest(face_ids=ids or [1], person_id=1, status=status))

    def state(self, face_id):
        return self.db.get_face_cluster_state([face_id])[str(face_id)]

    def test_confirmation_changes_only_the_selected_face(self):
        result = self.review("confirmed")
        self.assertTrue(result["is_user_labeled"])
        self.assertEqual(self.state(1), {"cluster_id": 1, "is_user_labeled": 1})
        self.assertEqual(self.state(2), {"cluster_id": 1, "is_user_labeled": 0})
        self.assertEqual(self.db.get_cluster(1)["review_status"], "confirmed")

    def test_pending_clears_manual_label_and_preserves_membership(self):
        self.review("confirmed")
        self.review("pending")
        self.assertEqual(self.state(1), {"cluster_id": 1, "is_user_labeled": 0})
        self.assertEqual(self.state(2), {"cluster_id": 1, "is_user_labeled": 0})

    def test_not_person_removes_only_selected_detection(self):
        self.review("not_person")
        self.assertEqual(self.state(1), {"cluster_id": None, "is_user_labeled": 1})
        self.assertEqual(self.state(2)["cluster_id"], 1)
        self.assertEqual(self.state(3)["cluster_id"], 2)

    def test_stale_membership_is_rejected_without_partial_changes(self):
        with self.assertRaises(HTTPException) as error:
            self.review("confirmed", [1, 3])
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(self.state(1)["is_user_labeled"], 0)

    def test_missing_face_is_rejected_without_partial_changes(self):
        with self.assertRaises(HTTPException) as error:
            self.review("confirmed", [1, 999])
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(self.state(1)["is_user_labeled"], 0)

    def test_operation_records_previous_manual_label_for_undo(self):
        result = self.review("confirmed")
        with self.db.connect() as conn:
            row = conn.execute("SELECT action,payload FROM user_operation WHERE id=?", (result["operation_id"],)).fetchone()
        import json
        payload = json.loads(row["payload"])
        self.assertEqual(row["action"], "move_faces")
        self.assertEqual(payload["before"]["1"], {"cluster_id": 1, "is_user_labeled": 0})


if __name__ == "__main__":
    unittest.main()
