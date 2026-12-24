"""Worker registry, notes and tags, partial evaluations."""
from alembic import op
import sqlalchemy as sa

revision="20261224_0003"
down_revision="20261222_0002"
branch_labels=None
depends_on=None

def upgrade():
    op.create_table("workers",
        sa.Column("id",sa.String(160),primary_key=True),sa.Column("owner_id",sa.String(160),nullable=True),
        sa.Column("hardware_json",sa.JSON(),nullable=False),sa.Column("capabilities_json",sa.JSON(),nullable=False),
        sa.Column("last_seen",sa.DateTime(timezone=True),nullable=False))
    with op.batch_alter_table("experiments") as batch:
        batch.add_column(sa.Column("notes",sa.Text(),nullable=True))
        batch.add_column(sa.Column("tags_json",sa.JSON(),nullable=True))
        batch.add_column(sa.Column("partial_evaluations_json",sa.JSON(),nullable=True))
        batch.add_column(sa.Column("notify_email",sa.String(320),nullable=True))

def downgrade():
    with op.batch_alter_table("experiments") as batch:
        for name in ("notify_email","partial_evaluations_json","tags_json","notes"):
            batch.drop_column(name)
    op.drop_table("workers")
