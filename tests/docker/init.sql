-- Only for the disposable postgres service in compose.test.yaml.
CREATE EXTENSION vector;
CREATE TABLE posts (
    id bigint PRIMARY KEY, post_type text, status text, category text,
    last_seen_at timestamptz, noticed_missing_at timestamptz, found_at timestamptz,
    location_x double precision, location_y double precision
);
CREATE TABLE post_embeddings (post_id bigint PRIMARY KEY REFERENCES posts, embedding vector(768));
INSERT INTO posts VALUES
    (101, 'FOUND', 'OPEN', 'OTHER', NULL, NULL, '2026-12-01T12:30:00+09:00', 10, 20),
    (102, 'LOST', 'OPEN', 'OTHER', '2026-12-01T12:00:00+09:00', '2026-12-01T13:00:00+09:00', NULL, 10, 20);
INSERT INTO post_embeddings SELECT id, array_fill(1::real, ARRAY[768])::vector FROM posts;
CREATE ROLE ai_reader LOGIN PASSWORD 'local-reader-only';
GRANT SELECT ON posts, post_embeddings TO ai_reader;
