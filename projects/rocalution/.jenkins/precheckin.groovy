#!/usr/bin/env groovy
// This shared library is available at https://github.com/ROCmSoftwarePlatform/rocJENKINS/
@Library('rocJenkins@pong') _

// This is file for internal AMD use.
// If you are interested in running your own Jenkins, please raise a github issue for assistance.

import com.amd.project.*
import com.amd.docker.*
import java.nio.file.Path

def runCI =
{
    nodeDetails, jobName, buildCommand, label ->

    def prj = new rocProject('rocALUTION', 'PreCheckin')
    // customize for project
    prj.paths.build_command = buildCommand
    prj.compiler.compiler_name = 'amdclang++'
    prj.compiler.compiler_path = '/opt/rocm/bin/amdclang++'
    prj.libraryDependencies = ['rocPRIM', 'hipBLAS-common', 'hipBLASLt', 'rocBLAS', 'rocSPARSE', 'rocRAND']

    // Define test architectures, optional rocm version argument is available
    def nodes = new dockerNodes(nodeDetails, jobName, prj)

    def commonGroovy

    boolean formatCheck = false

    def compileCommand =
    {
        platform, project->

        project.paths.construct_build_prefix()

        commonGroovy = load "${project.paths.project_src_prefix}/.jenkins/common.groovy"
        commonGroovy.runCompileCommand(platform, project)
    }

    def testCommand =
    {
        platform, project->

        // Direct GoogleTest runs miss the benchmark CLI and skip multi-rank tests.
        if (label in ['Host', 'MPI'])
        {
            def pattern = label == 'Host' ? '^rocalution-bench-invalid-' : '^rocalution-test-mpi-np2$'
            platform.runCommand(this, """#!/usr/bin/env bash
                set -ex
                cd "${project.paths.project_build_prefix}/build/release"
                export LD_LIBRARY_PATH="\$PWD/src\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
                ctest -R '${pattern}' --no-tests=error --output-on-failure
            """)
        }

        def gfilter = "*checkin*"
        // Host and MPI builds are CPU-only, so the gfx90a XNACK runs add nothing there.
        commonGroovy.runTestCommand(platform, project, gfilter, !(label in ['Host', 'MPI']))
    }

    def packageCommand =
    {
        platform, project->

        commonGroovy.runPackageCommand(platform, project, jobName, label)
    }

    buildProject(prj, formatCheck, nodes.dockerArray, compileCommand, testCommand, packageCommand)
}

// math-ci replaces the arch list with every architecture. A CPU-only build needs
// one agent, so fold the list into a single label expression. The library joins
// os and arch with &&, which yields ubuntu24-therock&&(gfx90a||gfx942||gfx950)
// and lets the scheduler take whichever of those agents is free.
def collapseArchList(jobNameList)
{
    def collapsed = [:]
    jobNameList.each { jobName, nodeDetails ->
        def platforms = [:]
        nodeDetails.each { os, archs ->
            // The machine-config value can be a String, a List or a String[], so
            // iterate anything that is not a single string.
            def items = []
            if (archs instanceof CharSequence)
                items << archs.toString()
            else
                archs.each { items << it.toString() }
            if (items.size() > 1)
                platforms[os] = ["(${items.join('||')})"]
            else
                platforms[os] = items
        }
        collapsed[jobName] = platforms
    }
    echo "CPU-only agents: ${collapsed}"
    return collapsed
}

def setupCI(urlJobName, jobNameList, buildCommand, runCI, label)
{
    jobNameList = auxiliary.appendJobNameList(jobNameList)

    // Host and MPI builds are CPU-only. Queue one agent, whichever configured
    // architecture is free, instead of one run per architecture.
    def nodesForRun = (label in ['Host', 'MPI']) ? collapseArchList(jobNameList) : jobNameList

    nodesForRun.each
    {
        jobName, nodeDetails->
        if (urlJobName == jobName)
            stage(label + ' ' + jobName) {
                runCI(nodeDetails, jobName, buildCommand, label)
            }
    }

    // For url job names that are not listed by the jobNameList i.e. compute-rocm-dkms-no-npi-1901
    if(!jobNameList.keySet().contains(urlJobName))
    {
        properties(auxiliary.addCommonProperties([pipelineTriggers([cron('0 1 * * *')])]))
        stage(label + ' ' + urlJobName) {
            runCI([ubuntu18:['gfx906']], urlJobName, buildCommand, label)
        }
    }
}

ci: {
    String urlJobName = auxiliary.getTopJobName(env.BUILD_URL)

    def propertyList = ["compute-rocm-dkms-no-npi":[pipelineTriggers([cron('0 1 * * 0')])],
                        "rocm-docker":[]]

    propertyList = auxiliary.appendPropertyList(propertyList)

    propertyList.each
    {
        jobName, property->
        if (urlJobName == jobName)
            properties(auxiliary.addCommonProperties(property))
    }

    def defaultJobNameList = ["compute-rocm-dkms-no-npi-hipclang":([ubuntu18:['gfx900'],centos7:['gfx906'],centos8:['any'],sles15sp1:['gfx908']]),
                              "rocm-docker":([ubuntu18:['gfx900'],centos7:['gfx906'],sles15sp1:['gfx908']])]

    def hostJobNameList = ["compute-rocm-dkms-no-npi":([ubuntu18:['gfx900']]),
                           "rocm-docker":([ubuntu18:['gfx900']])]

    def mpiJobNameList = ["compute-rocm-dkms-no-npi":([ubuntu18:['gfx900']]),
                          "rocm-docker":([ubuntu18:['gfx900']])]

    // The FindHIP shim of ROCm 7.18 compiles HIP sources with CXX (ROCM-34140)
    String defaultBuildCommand = './install.sh -c --compiler=/opt/rocm/bin/amdclang++'
    String hostBuildCommand = './install.sh -c --host --compiler=/opt/rocm/bin/amdclang++'
    String mpiBuildCommand = './install.sh -c --host --mpi=on --no-openmp --compiler=/opt/rocm/bin/amdclang++'

    // Keep these sequential. Each buildProject posts the job's single GitHub
    // status, so parallel variants report success before the others finish
    // and can overwrite a failure.
    setupCI(urlJobName, defaultJobNameList, defaultBuildCommand, runCI, '')
    setupCI(urlJobName, hostJobNameList, hostBuildCommand, runCI, 'Host')
    setupCI(urlJobName, mpiJobNameList, mpiBuildCommand, runCI, 'MPI')
}
