-- 동시에 시작하는 서버들이 같은 스키마를 한 번에 하나씩 초기화한다.
DO $bootstrap$
BEGIN
    PERFORM pg_advisory_xact_lock(hashtext(current_database()), hashtext(current_schema() || '.chat_schema'));

    -- client_sessions
    IF to_regclass(format('%I.client_sessions', current_schema())) IS NULL THEN
        CREATE TABLE client_sessions (
            id uuid DEFAULT gen_random_uuid() NOT NULL,
            token_hash varchar(64) NOT NULL,
            created_at timestamptz DEFAULT now() NOT NULL,
            last_active_at timestamptz DEFAULT now() NOT NULL,
            expires_at timestamptz NOT NULL,
            revoked_at timestamptz,
            metadata jsonb,
            CONSTRAINT chk_client_sessions_expires_at CHECK (expires_at > created_at),
            CONSTRAINT chk_client_sessions_last_active_at CHECK (last_active_at >= created_at),
            CONSTRAINT chk_client_sessions_revoked_at CHECK (revoked_at >= created_at),
            CONSTRAINT client_sessions_pkey PRIMARY KEY (id),
            CONSTRAINT client_sessions_token_hash_key UNIQUE (token_hash)
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'client_sessions'::regclass AND NOT attisdropped
              AND attname IN ('id', 'token_hash', 'created_at', 'last_active_at', 'expires_at', 'revoked_at', 'metadata')) < 7 THEN
            ALTER TABLE client_sessions
                ADD COLUMN IF NOT EXISTS id uuid DEFAULT gen_random_uuid() NOT NULL,
                ADD COLUMN IF NOT EXISTS token_hash varchar(64) NOT NULL,
                ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT now() NOT NULL,
                ADD COLUMN IF NOT EXISTS last_active_at timestamptz DEFAULT now() NOT NULL,
                ADD COLUMN IF NOT EXISTS expires_at timestamptz NOT NULL,
                ADD COLUMN IF NOT EXISTS revoked_at timestamptz,
                ADD COLUMN IF NOT EXISTS metadata jsonb;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'client_sessions'::regclass
                       AND conname = 'chk_client_sessions_expires_at') THEN
            ALTER TABLE client_sessions ADD CONSTRAINT chk_client_sessions_expires_at
                CHECK (expires_at > created_at);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'client_sessions'::regclass
                       AND conname = 'chk_client_sessions_last_active_at') THEN
            ALTER TABLE client_sessions ADD CONSTRAINT chk_client_sessions_last_active_at
                CHECK (last_active_at >= created_at);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'client_sessions'::regclass
                       AND conname = 'chk_client_sessions_revoked_at') THEN
            ALTER TABLE client_sessions ADD CONSTRAINT chk_client_sessions_revoked_at
                CHECK (revoked_at >= created_at);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'client_sessions'::regclass
                       AND conname = 'client_sessions_pkey') THEN
            ALTER TABLE client_sessions ADD CONSTRAINT client_sessions_pkey
                PRIMARY KEY (id);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'client_sessions'::regclass
                       AND conname = 'client_sessions_token_hash_key') THEN
            ALTER TABLE client_sessions ADD CONSTRAINT client_sessions_token_hash_key
                UNIQUE (token_hash);
        END IF;
    END IF;
    IF to_regclass(format('%I.idx_client_sessions_expires_at', current_schema())) IS NULL THEN
        CREATE INDEX idx_client_sessions_expires_at ON client_sessions (expires_at);
    END IF;

    -- conversations
    IF to_regclass(format('%I.conversations', current_schema())) IS NULL THEN
        CREATE TABLE conversations (
            id uuid DEFAULT gen_random_uuid() NOT NULL,
            client_session_id uuid NOT NULL,
            title varchar(255),
            channel varchar(20) DEFAULT 'TEXT' NOT NULL,
            status varchar(20) DEFAULT 'ACTIVE' NOT NULL,
            summary text,
            created_at timestamptz DEFAULT now() NOT NULL,
            updated_at timestamptz DEFAULT now() NOT NULL,
            ended_at timestamptz,
            deleted_at timestamptz,
            metadata jsonb,
            CONSTRAINT chk_conversations_channel CHECK (channel IN ('TEXT', 'VOICE', 'PHONE')),
            CONSTRAINT chk_conversations_deleted_at CHECK (deleted_at >= created_at),
            CONSTRAINT chk_conversations_ended_at CHECK (ended_at >= created_at),
            CONSTRAINT chk_conversations_status CHECK (status IN ('ACTIVE', 'WAITING', 'TRANSFERRED', 'COMPLETED', 'ABANDONED', 'FAILED')),
            CONSTRAINT conversations_pkey PRIMARY KEY (id),
            CONSTRAINT fk_conversations_client_session FOREIGN KEY (client_session_id) REFERENCES client_sessions(id) ON DELETE RESTRICT
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'conversations'::regclass AND NOT attisdropped
              AND attname IN ('id', 'client_session_id', 'title', 'channel', 'status', 'summary', 'created_at', 'updated_at', 'ended_at', 'deleted_at', 'metadata')) < 11 THEN
            ALTER TABLE conversations
                ADD COLUMN IF NOT EXISTS id uuid DEFAULT gen_random_uuid() NOT NULL,
                ADD COLUMN IF NOT EXISTS client_session_id uuid NOT NULL,
                ADD COLUMN IF NOT EXISTS title varchar(255),
                ADD COLUMN IF NOT EXISTS channel varchar(20) DEFAULT 'TEXT' NOT NULL,
                ADD COLUMN IF NOT EXISTS status varchar(20) DEFAULT 'ACTIVE' NOT NULL,
                ADD COLUMN IF NOT EXISTS summary text,
                ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT now() NOT NULL,
                ADD COLUMN IF NOT EXISTS updated_at timestamptz DEFAULT now() NOT NULL,
                ADD COLUMN IF NOT EXISTS ended_at timestamptz,
                ADD COLUMN IF NOT EXISTS deleted_at timestamptz,
                ADD COLUMN IF NOT EXISTS metadata jsonb;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'chk_conversations_channel') THEN
            ALTER TABLE conversations ADD CONSTRAINT chk_conversations_channel
                CHECK (channel IN ('TEXT', 'VOICE', 'PHONE'));
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'chk_conversations_deleted_at') THEN
            ALTER TABLE conversations ADD CONSTRAINT chk_conversations_deleted_at
                CHECK (deleted_at >= created_at);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'chk_conversations_ended_at') THEN
            ALTER TABLE conversations ADD CONSTRAINT chk_conversations_ended_at
                CHECK (ended_at >= created_at);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'chk_conversations_status') THEN
            ALTER TABLE conversations ADD CONSTRAINT chk_conversations_status
                CHECK (status IN ('ACTIVE', 'WAITING', 'TRANSFERRED', 'COMPLETED', 'ABANDONED', 'FAILED'));
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'conversations_pkey') THEN
            ALTER TABLE conversations ADD CONSTRAINT conversations_pkey
                PRIMARY KEY (id);
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'conversations'::regclass
                       AND conname = 'fk_conversations_client_session') THEN
            ALTER TABLE conversations ADD CONSTRAINT fk_conversations_client_session
                FOREIGN KEY (client_session_id) REFERENCES client_sessions(id) ON DELETE RESTRICT;
        END IF;
    END IF;
    IF to_regclass(format('%I.idx_conversations_client_session', current_schema())) IS NULL THEN
        CREATE INDEX idx_conversations_client_session ON conversations (client_session_id, created_at DESC);
    END IF;

    -- checkpoint_migrations
    IF to_regclass(format('%I.checkpoint_migrations', current_schema())) IS NULL THEN
        CREATE TABLE checkpoint_migrations (
            v integer NOT NULL,
            CONSTRAINT checkpoint_migrations_pkey PRIMARY KEY (v)
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'checkpoint_migrations'::regclass AND NOT attisdropped
              AND attname IN ('v')) < 1 THEN
            ALTER TABLE checkpoint_migrations
                ADD COLUMN IF NOT EXISTS v integer NOT NULL;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'checkpoint_migrations'::regclass
                       AND conname = 'checkpoint_migrations_pkey') THEN
            ALTER TABLE checkpoint_migrations ADD CONSTRAINT checkpoint_migrations_pkey
                PRIMARY KEY (v);
        END IF;
    END IF;

    -- checkpoints
    IF to_regclass(format('%I.checkpoints', current_schema())) IS NULL THEN
        CREATE TABLE checkpoints (
            thread_id text NOT NULL,
            checkpoint_ns text DEFAULT '' NOT NULL,
            checkpoint_id text NOT NULL,
            parent_checkpoint_id text,
            type text,
            checkpoint jsonb NOT NULL,
            metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
            CONSTRAINT checkpoints_pkey PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'checkpoints'::regclass AND NOT attisdropped
              AND attname IN ('thread_id', 'checkpoint_ns', 'checkpoint_id', 'parent_checkpoint_id', 'type', 'checkpoint', 'metadata')) < 7 THEN
            ALTER TABLE checkpoints
                ADD COLUMN IF NOT EXISTS thread_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS checkpoint_ns text DEFAULT '' NOT NULL,
                ADD COLUMN IF NOT EXISTS checkpoint_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS parent_checkpoint_id text,
                ADD COLUMN IF NOT EXISTS type text,
                ADD COLUMN IF NOT EXISTS checkpoint jsonb NOT NULL,
                ADD COLUMN IF NOT EXISTS metadata jsonb DEFAULT '{}'::jsonb NOT NULL;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'checkpoints'::regclass
                       AND conname = 'checkpoints_pkey') THEN
            ALTER TABLE checkpoints ADD CONSTRAINT checkpoints_pkey
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id);
        END IF;
    END IF;
    IF to_regclass(format('%I.checkpoints_thread_id_idx', current_schema())) IS NULL THEN
        CREATE INDEX checkpoints_thread_id_idx ON checkpoints (thread_id);
    END IF;

    -- checkpoint_blobs
    IF to_regclass(format('%I.checkpoint_blobs', current_schema())) IS NULL THEN
        CREATE TABLE checkpoint_blobs (
            thread_id text NOT NULL,
            checkpoint_ns text DEFAULT '' NOT NULL,
            channel text NOT NULL,
            version text NOT NULL,
            type text NOT NULL,
            blob bytea,
            CONSTRAINT checkpoint_blobs_pkey PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'checkpoint_blobs'::regclass AND NOT attisdropped
              AND attname IN ('thread_id', 'checkpoint_ns', 'channel', 'version', 'type', 'blob')) < 6 THEN
            ALTER TABLE checkpoint_blobs
                ADD COLUMN IF NOT EXISTS thread_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS checkpoint_ns text DEFAULT '' NOT NULL,
                ADD COLUMN IF NOT EXISTS channel text NOT NULL,
                ADD COLUMN IF NOT EXISTS version text NOT NULL,
                ADD COLUMN IF NOT EXISTS type text NOT NULL,
                ADD COLUMN IF NOT EXISTS blob bytea;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'checkpoint_blobs'::regclass
                       AND conname = 'checkpoint_blobs_pkey') THEN
            ALTER TABLE checkpoint_blobs ADD CONSTRAINT checkpoint_blobs_pkey
                PRIMARY KEY (thread_id, checkpoint_ns, channel, version);
        END IF;
    END IF;
    IF to_regclass(format('%I.checkpoint_blobs_thread_id_idx', current_schema())) IS NULL THEN
        CREATE INDEX checkpoint_blobs_thread_id_idx ON checkpoint_blobs (thread_id);
    END IF;

    -- checkpoint_writes
    IF to_regclass(format('%I.checkpoint_writes', current_schema())) IS NULL THEN
        CREATE TABLE checkpoint_writes (
            thread_id text NOT NULL,
            checkpoint_ns text DEFAULT '' NOT NULL,
            checkpoint_id text NOT NULL,
            task_id text NOT NULL,
            idx integer NOT NULL,
            channel text NOT NULL,
            type text,
            blob bytea NOT NULL,
            task_path text DEFAULT '' NOT NULL,
            CONSTRAINT checkpoint_writes_pkey PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        );
    ELSE
        IF (SELECT count(*) FROM pg_attribute
            WHERE attrelid = 'checkpoint_writes'::regclass AND NOT attisdropped
              AND attname IN ('thread_id', 'checkpoint_ns', 'checkpoint_id', 'task_id', 'idx', 'channel', 'type', 'blob', 'task_path')) < 9 THEN
            ALTER TABLE checkpoint_writes
                ADD COLUMN IF NOT EXISTS thread_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS checkpoint_ns text DEFAULT '' NOT NULL,
                ADD COLUMN IF NOT EXISTS checkpoint_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS task_id text NOT NULL,
                ADD COLUMN IF NOT EXISTS idx integer NOT NULL,
                ADD COLUMN IF NOT EXISTS channel text NOT NULL,
                ADD COLUMN IF NOT EXISTS type text,
                ADD COLUMN IF NOT EXISTS blob bytea NOT NULL,
                ADD COLUMN IF NOT EXISTS task_path text DEFAULT '' NOT NULL;
        END IF;

        IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = 'checkpoint_writes'::regclass
                       AND conname = 'checkpoint_writes_pkey') THEN
            ALTER TABLE checkpoint_writes ADD CONSTRAINT checkpoint_writes_pkey
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx);
        END IF;
    END IF;
    IF to_regclass(format('%I.checkpoint_writes_thread_id_idx', current_schema())) IS NULL THEN
        CREATE INDEX checkpoint_writes_thread_id_idx ON checkpoint_writes (thread_id);
    END IF;

    -- Schema represented by langgraph-checkpoint-postgres 3.3.0, migrations 0..9.
    IF EXISTS (SELECT FROM generate_series(0, 9) AS version(v)
               WHERE NOT EXISTS (SELECT FROM checkpoint_migrations m WHERE m.v = version.v)) THEN
        INSERT INTO checkpoint_migrations (v)
        SELECT generate_series(0, 9) ON CONFLICT (v) DO NOTHING;
    END IF;
END
$bootstrap$;
