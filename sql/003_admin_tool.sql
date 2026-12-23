-- sql/003_admin_tool.sql: memory_admin, the tool an admin uses to review records that wait for judging.
-- Run as the migration role (the table owner), after 001 and 002. Running it twice raises no error.
--
-- A call refused at the tool entry is written to decision_audit_log with its tool name, so the tool CHECK must name
-- every tool the server registers. The constraint is replaced with the same list plus memory_admin; existing rows
-- all name a tool of the old list, so the new constraint holds for them.
ALTER TABLE decision_audit_log DROP CONSTRAINT IF EXISTS decision_audit_log_tool_check;
ALTER TABLE decision_audit_log ADD CONSTRAINT decision_audit_log_tool_check CHECK (tool IN (
  'memory_record', 'memory_pending', 'memory_decide', 'memory_recall', 'memory_check_current', 'memory_retract',
  'memory_delete', 'memory_policy', 'propose', 'report_feedback', 'memory_admin'
));
