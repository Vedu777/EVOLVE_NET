"""Run the tests against a throwaway database, never the real data/evolve-net.db."""
import os
import tempfile

os.environ["EVOLVE_DATABASE_URL"] = "sqlite:///" + os.path.join(tempfile.mkdtemp(prefix="evolve-tests-"), "test.db").replace("\\", "/")
