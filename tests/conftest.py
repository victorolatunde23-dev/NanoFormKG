import warnings

import pytest

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from nanoformkg.graph.builder import KnowledgeGraphBuilder  # noqa: E402
from nanoformkg.synthetic import make_synthetic_formulations  # noqa: E402


@pytest.fixture(scope="session")
def synth_df():
    return make_synthetic_formulations(200, seed=1)


@pytest.fixture(scope="session")
def kg(synth_df):
    return KnowledgeGraphBuilder().add_formulations(synth_df).build()


SAMPLE_TEXT = (
    "Curcumin-loaded PLGA nanoparticles were prepared by nanoprecipitation using 1% PVA as stabilizer. "
    "The mean particle size was 152.3 ± 4.1 nm with a PDI of 0.12 ± 0.02. The zeta potential was "
    "-23.5 ± 1.2 mV and the encapsulation efficiency was 85.4 ± 2.3 %. Drug loading was 7.8%. "
    "The emulsion was sonicated for 2 min at 25 °C and stirred at 500 rpm."
)
