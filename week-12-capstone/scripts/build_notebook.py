"""Build the capstone notebook from verified project artifacts."""

import json
from textwrap import dedent

import nbformat

from src.config import PROJECT_ROOT
from src.eda import EDA_SUMMARY_PATH

NOTEBOOK_PATH = PROJECT_ROOT / "capstone_project.ipynb"


def markdown(text: str) -> nbformat.NotebookNode:
    """Create a formatted Markdown notebook cell."""
    return nbformat.v4.new_markdown_cell(
        dedent(text).strip()
    )


def code(text: str) -> nbformat.NotebookNode:
    """Create a formatted Python notebook cell."""
    return nbformat.v4.new_code_cell(
        dedent(text).strip()
    )


def build_notebook() -> nbformat.NotebookNode:
    """Construct the business narrative and EDA notebook."""
    report = json.loads(
        EDA_SUMMARY_PATH.read_text(encoding="utf-8")
    )

    if report["analysis_scope"] != "training_only":
        raise ValueError("EDA report must use training data only.")

    if len(report["charts"]) != 8:
        raise ValueError("Expected eight verified EDA charts.")

    cells = [
        markdown(
            """
            # Customer Churn Risk and Retention Intelligence

            **Week 12 — Comprehensive Data Science Capstone**

            This project develops a reproducible approach to customer
            churn prediction, risk explanation and retention
            prioritization.

            ## 1. Business Problem

            Businesses with recurring customer relationships may
            struggle to identify customers at risk of leaving before
            retention opportunities are lost.

            Limited retention resources make indiscriminate customer
            outreach inefficient.

            This project aims to identify customers with elevated
            churn risk, explain the factors associated with their
            predictions and support prioritized retention outreach.

            The intended stakeholders are customer retention teams,
            business analysts and customer relationship managers.

            This is an academic decision-support prototype.
            Dataset provenance and real-world applicability remain
            unverified.
            """
        ),
        markdown(
            """
            ## 2. Project Objectives

            1. Validate customer data and investigate quality concerns.
            2. Identify patterns associated with customer churn.
            3. Develop reproducible classification pipelines.
            4. Compare predictive models against simple baselines.
            5. Explain customer-level risk predictions.
            6. Rank customers for prioritized retention outreach.
            7. Deploy an interactive dashboard and prediction API.

            ## 3. Success Metrics

            | Category | Evaluation measures |
            |---|---|
            | Primary | Average Precision |
            | Classification | Precision, recall, F1, ROC-AUC |
            | Error analysis | Confusion matrix |
            | Business prioritization | Top 10% and 20% churn capture |
            | Financial impact | Assumption-based retention ROI |
            | Software quality | Automated tests and reproducibility |

            Average Precision is preferred because the positive
            churn class is relatively uncommon.

            Financial estimates will use explicitly labelled
            assumptions, not invented historical campaign results.
            """
        ),
        markdown(
            """
            ## 4. Reproducible Project Environment

            Implementation logic is maintained in reusable source
            modules. This notebook presents the analysis workflow
            and its verified results.
            """
        ),
        code(
            """
            import json
            import sys

            import pandas as pd
            from IPython.display import Image, Markdown, display

            from src.config import PROCESSED_DATA_DIR, REPORT_DIR
            from src.eda import EDA_SUMMARY_PATH
            from src.split import load_training_data

            print("Python version:", sys.version.split()[0])
            print("Pandas version:", pd.__version__)
            """
        ),
        markdown(
            """
            ## 5. Dataset Overview and Quality

            The following statistics come from the previously
            generated validation and quality reports.

            Only aggregate data-quality checks are presented for
            the complete dataset. Target-aware exploratory analysis
            uses the training partition exclusively.
            """
        ),
        code(
            """
            validation = json.loads(
                (PROCESSED_DATA_DIR / "data_validation.json")
                .read_text(encoding="utf-8")
            )

            quality = json.loads(
                (PROCESSED_DATA_DIR / "data_quality.json")
                .read_text(encoding="utf-8")
            )

            dataset_summary = pd.Series(
                {
                    "Customers": validation["rows"],
                    "Attributes": validation["columns"],
                    "Missing values": validation["total_missing_values"],
                    "Duplicate records": validation["duplicate_rows"],
                    "Duplicate IDs": validation[
                        "duplicate_customer_ids"
                    ],
                    "Overall churn rate": validation["churn_rate"],
                },
                name="Verified value",
            )

            display(dataset_summary.to_frame())
            """
        ),
        markdown(
            """
            ### 5.1 TotalCharges Data Quality Concern

            The cumulative charge attribute was compared against
            the simple arithmetic product of tenure and monthly
            charges.

            This product is not a verified accounting formula.
            Differences are investigated without modifying the
            original dataset.
            """
        ),
        code(
            """
            charge_quality = quality["total_charges_analysis"]

            display(
                pd.Series(
                    {
                        "Correlation": charge_quality["correlation"],
                        "Exact matches": charge_quality["exact_matches"],
                        "Mismatches": charge_quality["mismatches"],
                        "Mismatch percentage": charge_quality[
                            "mismatch_percentage"
                        ],
                        "Mean absolute difference": charge_quality[
                            "mean_absolute_difference"
                        ],
                    },
                    name="Quality result",
                ).to_frame()
            )

            display(
                Markdown(
                    "**Data handling decision:** "
                    + charge_quality["decision"]
                )
            )
            """
        ),
        markdown(
            """
            ## 6. Leakage Prevention and Dataset Splitting

            The project uses a fixed stratified 80/20 split.

            The split manifest is reused across exploration, model
            training and final evaluation.

            All target-aware EDA and model selection use the
            training partition. The holdout partition is reserved
            for final evaluation.
            """
        ),
        code(
            """
            training_data = load_training_data()

            eda = json.loads(
                EDA_SUMMARY_PATH.read_text(encoding="utf-8")
            )

            assert eda["analysis_scope"] == "training_only"
            assert eda["rows"] == len(training_data)

            print("Training records:", len(training_data))
            print("Training attributes:", training_data.shape[1])
            print("Training churn rate:", f"{eda['churn_rate']:.1%}")

            display(
                training_data["Churn"]
                .value_counts()
                .sort_index()
                .rename({0: "Retained", 1: "Churned"})
                .to_frame("Customers")
            )
            """
        ),
        markdown(
            """
            ## 7. Exploratory Data Analysis

            The following charts were generated using the reusable
            EDA module.

            Each visualization includes a business takeaway based
            on the training data. These descriptive associations
            do not establish causation.
            """
        ),
    ]

    for index, chart in enumerate(report["charts"]):
        cells.append(
            markdown(
                f"### 7.{index + 1} {chart['title']}"
            )
        )

        cells.append(
            code(
                f"""
                chart = eda["charts"][{index}]

                display(
                    Image(
                        filename=str(
                            REPORT_DIR / chart["figure"]
                        )
                    )
                )

                display(
                    Markdown(
                        "**Business takeaway:** "
                        + chart["takeaway"]
                    )
                )
                """
            )
        )

    cells.extend(
        [
            markdown(
                """
                ## 8. Critical Finding: Tenure and Churn

                The tenure distribution shows an unusually strong
                separation between churned and retained customers.

                This requires investigation of simple prediction
                rules, feature timing and possible synthetic
                label-generation processes.
                """
            ),
            code(
                """
                tenure_chart = next(
                    chart
                    for chart in eda["charts"]
                    if chart["title"] == "Churn by Tenure Band"
                )

                tenure_summary = pd.DataFrame(
                    tenure_chart["data"]
                )

                display(tenure_summary)

                short_tenure = tenure_summary.loc[
                    tenure_summary["group"].eq("<=12")
                ].iloc[0]

                other_groups = tenure_summary.loc[
                    tenure_summary["group"].ne("<=12")
                ]

                display(
                    Markdown(
                        f"**Review finding:** "
                        f"{short_tenure['churners']} churners "
                        "appear in the tenure <=12 group, "
                        f"compared with "
                        f"{other_groups['churners'].sum()} "
                        "in all other tenure groups."
                    )
                )
                """
            ),
            markdown(
                """
                ### 8.1 Implications for Model Development

                - Compare against a simple tenure-only rule.
                - Evaluate a tenure-only classification model.
                - Compare logistic regression with a limited
                  set of alternative models.
                - Investigate model performance without Tenure.
                - Investigate feature availability before churn.
                - Keep all selection decisions within training data.

                Strong predictive associations do not necessarily
                indicate leakage. Additional evidence is required.

                ## 9. Dataset and Business Limitations

                - Only 500 customers are available.
                - The positive churn class is imbalanced.
                - Dataset provenance is unverified.
                - Data may be synthetic or rule-generated.
                - TotalCharges has unresolved consistency concerns.
                - Churn definition and prediction horizon are unknown.
                - Age-related subgroup performance requires review.
                - Real-world model performance cannot be inferred.
                - Actual retention costs and campaign outcomes
                  are unavailable.

                ## 10. Next Phase: Model Development

                The next development phase will implement
                reusable preprocessing pipelines, baseline models,
                stratified cross-validation, feature investigation,
                model selection and final evaluation.

                No model performance results are claimed at this
                stage.
                """
            ),
        ]
    )

    notebook = nbformat.v4.new_notebook(cells=cells)

    notebook.metadata["kernelspec"] = {
        "display_name": "Python (Churn Capstone)",
        "language": "python",
        "name": "churn-capstone",
    }

    notebook.metadata["language_info"] = {
        "name": "python",
    }

    nbformat.validate(notebook)

    return notebook


def main() -> None:
    """Save the project notebook without overwriting existing work."""
    if NOTEBOOK_PATH.exists():
        raise FileExistsError(
            f"Notebook already exists: {NOTEBOOK_PATH}"
        )

    notebook = build_notebook()

    nbformat.write(notebook, NOTEBOOK_PATH)

    print(f"[PASS] Notebook created: {NOTEBOOK_PATH.name}")
    print(f"[PASS] Notebook cells: {len(notebook.cells)}")
    print("[PASS] Notebook structure validated")


if __name__ == "__main__":
    main()