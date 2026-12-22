"""Seed groups for repeated runs."""
from alembic import op
import sqlalchemy as sa

revision="20261222_0002"
down_revision="20261209_0001"
branch_labels=None
depends_on=None

def upgrade():
    op.create_table("experiment_groups",
        sa.Column("id",sa.String(36),primary_key=True),sa.Column("owner_id",sa.String(160),nullable=False),
        sa.Column("name",sa.String(200),nullable=False),sa.Column("base_config_json",sa.JSON(),nullable=False),
        sa.Column("seeds_json",sa.JSON(),nullable=False),sa.Column("created_at",sa.DateTime(timezone=True),nullable=False))
    op.create_index("ix_experiment_groups_owner_id","experiment_groups",["owner_id"])
    with op.batch_alter_table("experiments") as batch:
        batch.add_column(sa.Column("group_id",sa.String(36),nullable=True))
        batch.create_index("ix_experiments_group_id",["group_id"])

def downgrade():
    with op.batch_alter_table("experiments") as batch:
        batch.drop_index("ix_experiments_group_id")
        batch.drop_column("group_id")
    op.drop_table("experiment_groups")
