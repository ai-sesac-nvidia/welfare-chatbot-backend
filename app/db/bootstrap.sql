-- Chat schema for the current PostgreSQL search_path.
-- Run as a single statement so concurrent workers cannot race or see partial DDL.
DO $bootstrap$
DECLARE
    schema_name text := current_schema();
    item record;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtext(current_database()), hashtext(schema_name || '.chat_schema'));

    FOR item IN SELECT * FROM (VALUES
        ('client_sessions', 'id', 'uuid DEFAULT gen_random_uuid() NOT NULL'),
        ('client_sessions', 'token_hash', 'character varying(64) NOT NULL'),
        ('client_sessions', 'created_at', 'timestamp with time zone DEFAULT now() NOT NULL'),
        ('client_sessions', 'last_active_at', 'timestamp with time zone DEFAULT now() NOT NULL'),
        ('client_sessions', 'expires_at', 'timestamp with time zone NOT NULL'),
        ('client_sessions', 'revoked_at', 'timestamp with time zone'),
        ('client_sessions', 'metadata', 'jsonb'),
        ('conversations', 'id', 'uuid DEFAULT gen_random_uuid() NOT NULL'),
        ('conversations', 'client_session_id', 'uuid NOT NULL'),
        ('conversations', 'title', 'character varying(255)'),
        ('conversations', 'channel', 'character varying(20) DEFAULT ''TEXT''::character varying NOT NULL'),
        ('conversations', 'status', 'character varying(20) DEFAULT ''ACTIVE''::character varying NOT NULL'),
        ('conversations', 'summary', 'text'),
        ('conversations', 'created_at', 'timestamp with time zone DEFAULT now() NOT NULL'),
        ('conversations', 'updated_at', 'timestamp with time zone DEFAULT now() NOT NULL'),
        ('conversations', 'ended_at', 'timestamp with time zone'),
        ('conversations', 'deleted_at', 'timestamp with time zone'),
        ('conversations', 'metadata', 'jsonb'),
        ('checkpoint_migrations', 'v', 'integer NOT NULL'),
        ('checkpoints', 'thread_id', 'text NOT NULL'),
        ('checkpoints', 'checkpoint_ns', 'text DEFAULT ''''::text NOT NULL'),
        ('checkpoints', 'checkpoint_id', 'text NOT NULL'),
        ('checkpoints', 'parent_checkpoint_id', 'text'),
        ('checkpoints', 'type', 'text'),
        ('checkpoints', 'checkpoint', 'jsonb NOT NULL'),
        ('checkpoints', 'metadata', 'jsonb DEFAULT ''{}''::jsonb NOT NULL'),
        ('checkpoint_blobs', 'thread_id', 'text NOT NULL'),
        ('checkpoint_blobs', 'checkpoint_ns', 'text DEFAULT ''''::text NOT NULL'),
        ('checkpoint_blobs', 'channel', 'text NOT NULL'),
        ('checkpoint_blobs', 'version', 'text NOT NULL'),
        ('checkpoint_blobs', 'type', 'text NOT NULL'),
        ('checkpoint_blobs', 'blob', 'bytea'),
        ('checkpoint_writes', 'thread_id', 'text NOT NULL'),
        ('checkpoint_writes', 'checkpoint_ns', 'text DEFAULT ''''::text NOT NULL'),
        ('checkpoint_writes', 'checkpoint_id', 'text NOT NULL'),
        ('checkpoint_writes', 'task_id', 'text NOT NULL'),
        ('checkpoint_writes', 'idx', 'integer NOT NULL'),
        ('checkpoint_writes', 'channel', 'text NOT NULL'),
        ('checkpoint_writes', 'type', 'text'),
        ('checkpoint_writes', 'blob', 'bytea NOT NULL'),
        ('checkpoint_writes', 'task_path', 'text DEFAULT ''''::text NOT NULL')
    ) AS spec(tbl, col, definition) LOOP
        IF to_regclass(format('%I.%I', schema_name, item.tbl)) IS NULL THEN
            EXECUTE format('CREATE TABLE %I.%I ()', schema_name, item.tbl);
        END IF;
        IF NOT EXISTS (SELECT FROM pg_attribute
                       WHERE attrelid = to_regclass(format('%I.%I', schema_name, item.tbl))
                         AND attname = item.col AND NOT attisdropped) THEN
            EXECUTE format('ALTER TABLE %I.%I ADD COLUMN %I %s',
                           schema_name, item.tbl, item.col, item.definition);
        END IF;
    END LOOP;

    FOR item IN SELECT * FROM (VALUES
        ('client_sessions', 'chk_client_sessions_expires_at', 'CHECK ((expires_at > created_at))'),
        ('client_sessions', 'chk_client_sessions_last_active_at', 'CHECK ((last_active_at >= created_at))'),
        ('client_sessions', 'chk_client_sessions_revoked_at', 'CHECK ((revoked_at >= created_at))'),
        ('client_sessions', 'client_sessions_pkey', 'PRIMARY KEY (id)'),
        ('client_sessions', 'client_sessions_token_hash_key', 'UNIQUE (token_hash)'),
        ('conversations', 'chk_conversations_channel', 'CHECK (((channel)::text = ANY ((ARRAY[''TEXT''::character varying, ''VOICE''::character varying, ''PHONE''::character varying])::text[])))'),
        ('conversations', 'chk_conversations_deleted_at', 'CHECK ((deleted_at >= created_at))'),
        ('conversations', 'chk_conversations_ended_at', 'CHECK ((ended_at >= created_at))'),
        ('conversations', 'chk_conversations_status', 'CHECK (((status)::text = ANY ((ARRAY[''ACTIVE''::character varying, ''WAITING''::character varying, ''TRANSFERRED''::character varying, ''COMPLETED''::character varying, ''ABANDONED''::character varying, ''FAILED''::character varying])::text[])))'),
        ('conversations', 'conversations_pkey', 'PRIMARY KEY (id)'),
        ('conversations', 'fk_conversations_client_session', 'FOREIGN KEY (client_session_id) REFERENCES client_sessions(id) ON DELETE RESTRICT'),
        ('checkpoint_migrations', 'checkpoint_migrations_pkey', 'PRIMARY KEY (v)'),
        ('checkpoints', 'checkpoints_pkey', 'PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)'),
        ('checkpoint_blobs', 'checkpoint_blobs_pkey', 'PRIMARY KEY (thread_id, checkpoint_ns, channel, version)'),
        ('checkpoint_writes', 'checkpoint_writes_pkey', 'PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)')
    ) AS spec(tbl, name, definition) LOOP
        IF NOT EXISTS (SELECT FROM pg_constraint
                       WHERE conrelid = to_regclass(format('%I.%I', schema_name, item.tbl))
                         AND conname = item.name) THEN
            EXECUTE format('ALTER TABLE %I.%I ADD CONSTRAINT %I %s',
                           schema_name, item.tbl, item.name, item.definition);
        END IF;
    END LOOP;

    FOR item IN SELECT * FROM (VALUES
        ('idx_client_sessions_expires_at', 'CREATE INDEX idx_client_sessions_expires_at ON client_sessions USING btree (expires_at)'),
        ('idx_conversations_client_session', 'CREATE INDEX idx_conversations_client_session ON conversations USING btree (client_session_id, created_at DESC)'),
        ('checkpoints_thread_id_idx', 'CREATE INDEX checkpoints_thread_id_idx ON checkpoints USING btree (thread_id)'),
        ('checkpoint_blobs_thread_id_idx', 'CREATE INDEX checkpoint_blobs_thread_id_idx ON checkpoint_blobs USING btree (thread_id)'),
        ('checkpoint_writes_thread_id_idx', 'CREATE INDEX checkpoint_writes_thread_id_idx ON checkpoint_writes USING btree (thread_id)')
    ) AS spec(name, definition) LOOP
        IF to_regclass(format('%I.%I', schema_name, item.name)) IS NULL THEN
            EXECUTE item.definition;
        END IF;
    END LOOP;

    -- Schema represented by langgraph-checkpoint-postgres 3.3.0, migrations 0..9.
    IF EXISTS (SELECT FROM generate_series(0, 9) AS version(v)
               WHERE NOT EXISTS (SELECT FROM checkpoint_migrations m WHERE m.v = version.v)) THEN
        INSERT INTO checkpoint_migrations (v)
        SELECT generate_series(0, 9) ON CONFLICT (v) DO NOTHING;
    END IF;
END
$bootstrap$;
