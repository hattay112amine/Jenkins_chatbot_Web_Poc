import pytest

import main


PIPELINE_XML = """<flow-definition>
  <definition class="org.jenkinsci.plugins.workflow.cps.CpsFlowDefinition">
    <script>pipeline {
  stages { stage('Build') { steps { sh 'make' } } }
}</script>
  </definition>
</flow-definition>"""

FREESTYLE_XML = """<project>
  <builders>
    <hudson.tasks.Shell>
      <command>#!/bin/bash
make test</command>
    </hudson.tasks.Shell>
  </builders>
</project>"""


def test_extract_and_update_job_scripts_round_trip():
    pipeline = main.extract_inline_pipeline_script(PIPELINE_XML)
    assert "pipeline {" in pipeline
    assert main.extract_job_script_and_type(PIPELINE_XML) == ("groovy", pipeline)
    updated = main.update_pipeline_script_in_config(PIPELINE_XML, "pipeline { stages {} }")
    assert main.extract_inline_pipeline_script(updated) == "pipeline { stages {} }"

    shell = main.extract_freestyle_shell_script(FREESTYLE_XML)
    assert "make test" in shell
    assert main.extract_job_script_and_type(FREESTYLE_XML) == ("bash", shell)
    updated_shell = main.update_freestyle_shell_in_config(FREESTYLE_XML, "echo fixed")
    assert main.extract_freestyle_shell_script(updated_shell) == "echo fixed"


def test_script_xml_missing_elements_and_unsupported_raise():
    with pytest.raises(ValueError):
        main.extract_inline_pipeline_script("<project />")
    with pytest.raises(ValueError):
        main.extract_freestyle_shell_script("<project />")
    with pytest.raises(ValueError, match="supported"):
        main.extract_job_script_and_type("<project />")
    with pytest.raises(ValueError):
        main.update_pipeline_script_in_config("<project />", "x")
    with pytest.raises(ValueError):
        main.update_freestyle_shell_in_config("<project><builders /></project>", "x")


def test_patch_inline_groovy_script_paths():
    current = "pipeline { stages { stage('Build') { steps { sh 'make' } } } }"
    full = "pipeline { stages { stage('Test') { steps { sh 'make test' } } } }"
    assert main.patch_inline_groovy_script(current, "ignored", full) == full
    assert main.patch_inline_groovy_script(current, "sh 'make'", "sh 'make test'") == (
        "pipeline { stages { stage('Build') { steps { sh 'make test' } } } }"
    )
    assert main.patch_inline_groovy_script("echo old value", "echo old", "echo new") == "echo new value"
    with pytest.raises(ValueError, match="Unable to safely patch"):
        main.patch_inline_groovy_script("echo unchanged", "missing", "replacement")
