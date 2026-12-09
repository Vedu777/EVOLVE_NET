"""Initial datasets, experiments, and architecture tables."""
from alembic import op
import sqlalchemy as sa

revision="20261209_0001"
down_revision=None
branch_labels=None
depends_on=None

def upgrade():
    op.create_table("datasets",
        sa.Column("id",sa.String(36),primary_key=True),sa.Column("owner_id",sa.String(160),nullable=False),
        sa.Column("name",sa.String(200),nullable=False),sa.Column("path",sa.Text(),nullable=False),
        sa.Column("metadata_json",sa.JSON(),nullable=False),sa.Column("created_at",sa.DateTime(timezone=True),nullable=False))
    op.create_index("ix_datasets_owner_id","datasets",["owner_id"])
    op.create_table("experiments",
        sa.Column("id",sa.String(36),primary_key=True),sa.Column("owner_id",sa.String(160),nullable=False),
        sa.Column("dataset_id",sa.String(36),sa.ForeignKey("datasets.id"),nullable=False),
        sa.Column("name",sa.String(200),nullable=False),sa.Column("algorithm",sa.String(60),nullable=False),
        sa.Column("status",sa.String(30),nullable=False),sa.Column("config_json",sa.JSON(),nullable=False),
        sa.Column("progress_json",sa.JSON(),nullable=False),sa.Column("result_json",sa.JSON(),nullable=True),
        sa.Column("error",sa.Text(),nullable=True),sa.Column("cancel_requested",sa.Integer(),nullable=False),
        sa.Column("worker_id",sa.String(160),nullable=True),sa.Column("heartbeat_at",sa.DateTime(timezone=True),nullable=True),
        sa.Column("created_at",sa.DateTime(timezone=True),nullable=False),sa.Column("updated_at",sa.DateTime(timezone=True),nullable=False))
    for col in ("owner_id","dataset_id","algorithm","status","created_at"):
        op.create_index("ix_experiments_"+col,"experiments",[col])
    op.create_table("architectures",
        sa.Column("id",sa.String(80),primary_key=True),sa.Column("experiment_id",sa.String(36),sa.ForeignKey("experiments.id",ondelete="CASCADE"),nullable=False),
        sa.Column("genome_json",sa.JSON(),nullable=False),sa.Column("metrics_json",sa.JSON(),nullable=False),
        sa.Column("status",sa.String(30),nullable=False),sa.Column("generation",sa.Integer(),nullable=True),
        sa.Column("lineage_json",sa.JSON(),nullable=False),sa.Column("created_at",sa.DateTime(timezone=True),nullable=False))
    op.create_index("ix_architectures_experiment_id","architectures",["experiment_id"])
    op.create_index("ix_architectures_status","architectures",["status"])
    op.create_index("ix_architectures_experiment_status","architectures",["experiment_id","status"])

def downgrade():
    op.drop_table("architectures");op.drop_table("experiments");op.drop_table("datasets")
