-- Test fixture only: vetoes the DELETE of a NOTE whose content carries the
-- marker "vetoeddelete", so that one delete of a call can succeed and a later
-- one be refused, exercising the rollback of the delete that succeeded.
CREATE TRIGGER IF NOT EXISTS veto_marked_note_delete
BEFORE DELETE ON thought
WHEN OLD.thought_type = 'NOTE' AND OLD.content LIKE '%vetoeddelete%'
BEGIN
    SELECT RAISE(IGNORE);
END;
