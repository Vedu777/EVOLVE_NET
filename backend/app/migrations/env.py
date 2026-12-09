from logging.config import fileConfig
import os
from alembic import context
from sqlalchemy import engine_from_config, pool
from backend.app.database import Base
from backend.app import db_models  # noqa: F401 - register ORM tables

config=context.config
if config.config_file_name:fileConfig(config.config_file_name)
target_metadata=Base.metadata

def database_url():
    value=os.getenv("EVOLVE_DATABASE_URL",config.get_main_option("sqlalchemy.url"))
    if value.startswith("postgres://"):return "postgresql+psycopg://"+value[len("postgres://"):]
    if value.startswith("postgresql://"):return "postgresql+psycopg://"+value[len("postgresql://"):]
    return value

def run_migrations_offline():
    context.configure(url=database_url(),target_metadata=target_metadata,literal_binds=True,compare_type=True)
    with context.begin_transaction():context.run_migrations()

def run_migrations_online():
    section=config.get_section(config.config_ini_section) or {};section["sqlalchemy.url"]=database_url()
    connectable=engine_from_config(section,prefix="sqlalchemy.",poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection,target_metadata=target_metadata,compare_type=True)
        with context.begin_transaction():context.run_migrations()

if context.is_offline_mode():run_migrations_offline()
else:run_migrations_online()
