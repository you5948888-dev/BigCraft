"""16 个 Generator 子类与注册表（模块 M03）。

覆盖 17 个交付物：DOC-01~DOC-16 + SYS-01（合规检查报告）。
其中 DOC-03 商务偏离表与 DOC-10 技术偏离表**共用** ``DeviationTableGenerator``，
通过 ``deviation_type`` 参数区分。
"""

from src.generator.generators.after_sales_plan import AfterSalesPlanGenerator
from src.generator.generators.base import (
    BaseGenerator,
    GenerationContext,
    SimpleDocumentGenerator,
)
from src.generator.generators.bid_strategy import BidStrategyGenerator
from src.generator.generators.company_intro import CompanyIntroGenerator
from src.generator.generators.compliance_report import ComplianceReportGenerator
from src.generator.generators.cover_letter import CoverLetterGenerator
from src.generator.generators.demo_plan import DemoPlanGenerator
from src.generator.generators.deviation_table import DeviationTableGenerator
from src.generator.generators.implementation_plan import ImplementationPlanGenerator
from src.generator.generators.innovation_plan import InnovationPlanGenerator
from src.generator.generators.personnel_intro import PersonnelIntroGenerator
from src.generator.generators.project_cases import ProjectCasesGenerator
from src.generator.generators.qualification import QualificationGenerator
from src.generator.generators.service_commitment import ServiceCommitmentGenerator
from src.generator.generators.simulated_evaluation import SimulatedEvaluationGenerator
from src.generator.generators.technical_proposal import TechnicalProposalGenerator
from src.generator.generators.training_plan import TrainingPlanGenerator

#: 全部 Generator 类（16 个）
GENERATOR_CLASSES: tuple[type[BaseGenerator], ...] = (
    CoverLetterGenerator,               # DOC-01
    CompanyIntroGenerator,              # DOC-02
    DeviationTableGenerator,            # DOC-03 / DOC-10
    ProjectCasesGenerator,              # DOC-04
    ServiceCommitmentGenerator,         # DOC-05
    TechnicalProposalGenerator,         # DOC-06
    ImplementationPlanGenerator,        # DOC-07
    TrainingPlanGenerator,              # DOC-08
    AfterSalesPlanGenerator,            # DOC-09
    QualificationGenerator,             # DOC-11
    PersonnelIntroGenerator,            # DOC-12
    DemoPlanGenerator,                  # DOC-13
    InnovationPlanGenerator,            # DOC-14
    SimulatedEvaluationGenerator,       # DOC-15
    BidStrategyGenerator,               # DOC-16
    ComplianceReportGenerator,         # SYS-01
)


def get_generator_registry() -> dict[str, type[BaseGenerator]]:
    """返回 ``{类名: 类}`` 注册表。

    配置校验器据此核对 ``document_types.yaml`` 中声明的 ``generator`` 是否存在。
    """
    return {cls.__name__: cls for cls in GENERATOR_CLASSES}


def get_registry_by_key() -> dict[str, type[BaseGenerator]]:
    """返回 ``{注册键: 类}`` 映射。"""
    return {cls.key: cls for cls in GENERATOR_CLASSES}


__all__ = [
    "BaseGenerator",
    "SimpleDocumentGenerator",
    "GenerationContext",
    "GENERATOR_CLASSES",
    "get_generator_registry",
    "get_registry_by_key",
    "CoverLetterGenerator",
    "CompanyIntroGenerator",
    "DeviationTableGenerator",
    "ProjectCasesGenerator",
    "ServiceCommitmentGenerator",
    "TechnicalProposalGenerator",
    "ImplementationPlanGenerator",
    "TrainingPlanGenerator",
    "AfterSalesPlanGenerator",
    "QualificationGenerator",
    "PersonnelIntroGenerator",
    "DemoPlanGenerator",
    "InnovationPlanGenerator",
    "SimulatedEvaluationGenerator",
    "BidStrategyGenerator",
    "ComplianceReportGenerator",
]
