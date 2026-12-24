"""Per-user compute worker keys."""
from alembic import op
import sqlalchemy as sa

revision="20261224_0004"
down_revision="20261224_0003"
branch_labels=None
depends_on=None

def upgrade():
    op.create_table("worker_tokens",
        sa.Column("id",sa.String(36),primary_key=True),sa.Column("owner_id",sa.String(160),nullable=False),
        sa.Column("name",sa.String(80),nullable=False),sa.Column("token_hash",sa.String(64),nullable=False),
        sa.Column("created_at",sa.DateTime(timezone=True),nullable=False),
        sa.Column("last_used_at",sa.DateTime(timezone=True),nullable=True))
    op.create_index("ix_worker_tokens_owner_id","worker_tokens",["owner_id"])
    op.create_index("ix_worker_tokens_token_hash","worker_tokens",["token_hash"],unique=True)

def downgrade():
    op.drop_table("worker_tokens")
