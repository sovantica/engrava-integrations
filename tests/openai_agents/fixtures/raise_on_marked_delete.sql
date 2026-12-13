-- Test fixture only: raises (rather than silently vetoing) when a row whose
-- essence carries a specific marker is deleted. Used by
-- test_destructive_operations_interrupted.py for the trigger-generated
-- error form of the "a deletion raises" case: the error comes from this
-- trigger, through the core, not from a test double raising one.
CREATE TRIGGER IF NOT EXISTS raise_on_marked_delete
BEFORE DELETE ON thought
WHEN OLD.essence LIKE '%clear-trigger-raise-marker%'
BEGIN
    SELECT RAISE(ABORT, 'injected by raise_on_marked_delete trigger');
END;
