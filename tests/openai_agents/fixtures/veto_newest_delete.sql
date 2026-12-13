-- Test fixture only: vetoes every DELETE of a session-item row (NOTE-typed,
-- pinned) on the `thought` table. Used by test_pop_concurrency.py to force
-- `delete_thought` to report `False` (a decisive veto) rather than actually
-- removing the row, exercising pop_item's own handling of that case.
CREATE TRIGGER IF NOT EXISTS veto_note_delete
BEFORE DELETE ON thought
WHEN OLD.thought_type = 'NOTE'
BEGIN
    SELECT RAISE(IGNORE);
END;
