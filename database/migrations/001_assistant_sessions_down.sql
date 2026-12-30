-- TalentFlow AI — C5 Phase 6 Reversible Migration (DOWN)
-- Cleanly removes Module 7 conversational session tables without touching shared tables.

DROP TABLE IF EXISTS assistant_messages;
DROP TABLE IF EXISTS assistant_sessions;
