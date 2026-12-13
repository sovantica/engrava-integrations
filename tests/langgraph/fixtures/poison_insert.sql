-- Test fixture only: raises once a row whose essence carries a specific
-- marker is actually inserted into `thought` (AFTER, not BEFORE -- this
-- needs the row's own insert to genuinely happen as part of the
-- triggering statement before the surrounding batch sees a failure).
-- Used by the rollback tests that must inject a failure during or after
-- the insert phase, never only the delete phase: a BEFORE DELETE veto
-- (see veto_newest_delete.sql in the other adapter's own fixtures) can
-- only ever fail before any insert in the same batch is attempted,
-- since this adapter always runs deletes/updates before its one bulk
-- insert.
CREATE TRIGGER IF NOT EXISTS poison_note_insert
AFTER INSERT ON thought
WHEN NEW.thought_type = 'NOTE' AND NEW.essence LIKE '%poison-insert-marker%'
BEGIN
    SELECT RAISE(ABORT, 'injected by poison_note_insert trigger');
END;
