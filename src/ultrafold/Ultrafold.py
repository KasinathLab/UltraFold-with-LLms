#!/usr/bin/env python
#  Primary script to run the SuperFold analysis pipeline (in other words RUN THIS SCRIPT)
#
#  - Requires a .map file as an argument (see README for details)
#  - Requires the following programs be executable from any location (i.e. in the PATH):
#        python, Fold, partition, ProbabilityPlot
#  - Take a look at the README for other required modules, installation, and execution help.
#  - Public release 1.2
#  - Copyright Greggory M Rice 2014
#           Copyright for Shapemapper 2.2 DMS compatibility David Mitchell III 2023

#  - Update: Sep 30, 2020: Addressed issues with SHAPE reactivity not displaying on Shannon entropy plot.
#			Altered the Shannon Entropy plot to display Shannon and SHAPE on separate y axes.
#			Fixed np.nan issue with SHAPE plotting.
#			-999 values no longer counted as low SHAPE when determining low SHAPE/low Shannon regions
#			Fixed issue with beginning of sequence being incorrectly included in low SHAPE/low Shannon region
#
#  - Update: Jul 25, 2023: Added compatibility with DMS functionality in Shapemapper 2.2
##################################################################################
# GPL statement:
# This file is part of Shapemapper.
#
# SuperFold is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SuperFold is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with SuperFold.  If not, see <http://www.gnu.org/licenses/>.

# 25 July 2023
# all rights reserved
# 1.2 build
##################################################################################
import argparse, sys, os, subprocess, hashlib, time
from RNAtools import dotPlot, CT, padCT, writeSHAPE
import pandas as pd
import math

# set the plotting environment to be non-interactive
import matplotlib as mtl
mtl.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# import arc drawing functions
from drawArcRibbons_simple import writeManyPlot as arcplot
import numpy as np
from PyCircleCompareSF import makeCircle

class shapeMAP:
    def __init__(self,fIN):
        self.seq    = []
        self.ntNum  = []
        self.shape  = []
        self.stdErr = []
        self.zfactor = []
        
        if fIN:
            parsed = self.readFile(fIN)
            
            self.ntNum = list(map(int,parsed[0]))
            self.shape = list(map(float,parsed[1]))
            self.stdErr= list(map(float,parsed[2]))
            self.seq = parsed[3]
            
            if len(list(parsed.keys())) == 5:
                try:
                    self.zfactor = list(map(float,parsed[4]))
                except:
                    print("formatting error: {0}\nNon float in zfactor column".format(fIN))
                    sys.exit()
            # replace T's with U's
            for i in range(len(self.seq)):
                if self.seq[i] == "T": self.seq[i] = "U"
            
    
    def readFile(self,fIN):
        data = {}
        lineNum = 0
        for line in open(fIN, "r").readlines():
            x = line.rstrip().split()
            
            # initialize an array obj for the first line
            if lineNum == 0:
                for i in range(len(x)):
                    data[i] = [x[i]]
            
            # populate the array obj
            else:
                for i in range(len(x)):
                    data[i].append(x[i])
            
            lineNum += 1
        
        
        return data


def main():
    
    # Start the stopwatch
    startTime = time.time()
    
    # Parse the input arguments
    args = parseArgs()

    # Check that the external tools the chosen engine needs are available
    runCheck(args.engine, args.eternafoldParams)

    # Set the results directory paths
    currDir = os.getcwd()
    resultsFile = 'results_' + args.safeName
    resultsDir = os.path.join(currDir, 'results')

    print('Current Directory:', currDir)
    print('Results Directory:', resultsDir)
    print('Results Log File:', resultsFile)

    try:
        os.mkdir(resultsDir)
    except:
        pass

    try:
        os.mkdir(os.path.join(resultsDir, "regions"))
    except:
        pass

    # write run provenance next to the outputs (engine, params, input/params checksums)
    try:
        manifestPath = os.path.join(resultsDir, "run_manifest_{0}.txt".format(args.safeName))
        _writeRunManifest(args, manifestPath)
        sys.stderr.write("UltraFold run: engine={0}  input={1}  (provenance: {2})\n".format(
            args.engine, os.path.basename(args.profileFile), manifestPath))
    except Exception as e:
        sys.stderr.write("WARNING: could not write run manifest: {0}\n".format(e))

    # Set location of the logfile
    logFile = open("{0}/log_{1}.txt".format(resultsDir,resultsFile), "a")
    sys.stdout = logFile
    print("log file location: {0}/log_{1}.txt".format(resultsDir, resultsFile), file=sys.stderr)
    banner_width = 63  # Change this value to adjust the width as needed
    print(("\n" * 3 + "#" * banner_width))
    print(r"""
#          (           (              (        )   (    (      #
#          )\ )  *   ) )\ )    (      )\ )  ( /(   )\ ) )\ )   #
#      (  (()/(` )  /((()/(    )\    (()/(  )\()) (()/((()/(   #
#      )\  /(_))( )(_))/(_))((((_)(   /(_))((_)\   /(_))/(_))  #
#   _ ((_)(_)) (_(_())(_))   )\ _ )\ (_))_|  ((_) (_)) (_))_   #
#  | | | || |  |_   _|| _ \  (_)_\(_)| |_   / _ \ | |   |   \  #
#  | |_| || |__  | |  |   /   / _ \  | __| | (_) || |__ | |) | #
#   \___/ |____| |_|  |_|_\  /_/ \_\ |_|    \___/ |____||___/  #
#                                                              #
""")                             
    print(("#" * banner_width))
    print(("#{0:^{1}}#".format("", banner_width - 2)))
    print(("#{0:^{1}}#".format("Ultrafold ver. {0} - 8 June 2026".format(UF_VERSION), banner_width - 2)))
    print(("#{0:^{1}}#".format("Adaptation of Superfold ver. 1.2 - 21 July 2023", banner_width - 2)))
    print(("#{0:^{1}}#".format("Developed by George Stephenson", banner_width - 2)))
    print(("#{0:^{1}}#".format("", banner_width - 2))) 
    print(("#{0:^{1}}#".format("starting job: " + args.safeName, banner_width - 2)))
    print(("#{0:^{1}}#".format(time.strftime("%c"), banner_width - 2)))
    print(("#{0:^{1}}#".format("", banner_width - 2)))
    print(("#" * banner_width + "\n\n# Job Submitted with following attributes:"))
    print((args, "\n"))
    
    # Run the partition function
    print("\nstarting Partition function calculation...", file=sys.stderr)
    partitionPairing = dotPlot()
    
    if args.engine == 'rnastructure':
        partitionPairing = generateAndRunPartition_rnastructure(args.mapObj, args.DMS, args.allConstraints,
                                                args.partitionWindowSize, args.partitionStepSize,
                                                args.safeName, args.SHAPEslope,
                                                args.SHAPEintercept, args.np,
                                                args.maxPairingDist,
                                                args.trimInterior)
    elif args.engine == 'rinalmo':
        partitionPairing = generateAndRunPartition_rinalmo(args.mapObj, args.safeName, args.np, device=args.device)
    else:
        partitionPairing = generateAndRunPartition(args.mapObj, args.DMS, args.allConstraints,
                                                args.partitionWindowSize, args.partitionStepSize,
                                                args.safeName, args.SHAPEslope,
                                                args.SHAPEintercept, args.np,
                                                args.maxPairingDist,
                                                args.eternafoldParams, args.kappa,
                                                args.trimInterior)
    
    # Write the partition function file
    partitionFileName = "{0}/merged_{1}.dp".format(resultsDir, args.safeName)
    
    partitionPairing.writeDP(partitionFileName)

    # Get the 99% most probable pairs to use as constraints in folding
    probablePairs99 = partitionPairing.requireProb(0.004364805402450088).pairList()
    dsConstraint = {0: [], 1: []}
    for i, j in probablePairs99:
        dsConstraint[0].append(i)
        dsConstraint[1].append(j)
    
    print("Checking partitionPairing attributes...")
    print("Partition Pairing object type:", type(partitionPairing))
    print("Self length value:", getattr(partitionPairing, 'length', 'length not defined'))

    # Calculate Shannon entropy
    bpShannonEntropy = partitionPairing.calcShannon()
    
    # Write the Shannon entropy in .shape format
    shannonEntropyName = "{0}/shannon_{1}.txt".format(resultsDir, args.safeName)
    writeSHAPE(bpShannonEntropy, shannonEntropyName)
    
    # Generate the folded structure model
    print("starting Fold...", file=sys.stderr)
    
    initialStructure = CT()
    if args.engine == 'rnastructure':
        initialStructure = generateAndRunFold_rnastructure(args.mapObj, args.DMS, args.allConstraints, dsConstraint, args.foldWindowSize,
                                          args.foldStepSize, args.safeName, args.SHAPEslope, args.SHAPEintercept, args.np,
                                          args.maxPairingDist)
    else:
        initialStructure = generateAndRunFold(args.mapObj, args.DMS, args.allConstraints, dsConstraint, args.foldWindowSize,
                                          args.foldStepSize, args.safeName, args.SHAPEslope, args.SHAPEintercept, args.np,
                                          args.maxPairingDist,
                                          args.eternafoldParams, args.kappa)
    
    # Write the folded structure
    initialStructureFileName = "{0}/merged_{1}.ct".format(resultsDir, args.safeName)
    initialStructure.writeCT(initialStructureFileName)

    # Write final files and figures
    print("drawing figures...", file=sys.stderr)
    
    # Add in former pk constraints
    pkPair = []
    for i, j in zip(args.dsConstraints[0], args.dsConstraints[1]):
        pkPair.append((i, j))
    nonPKpairs = initialStructure.pairList()
    finalStructure = CT()
    finalStructure.pair2CT(nonPKpairs + pkPair, seq=initialStructure.seq, name='finalStructure wPKs')
    finalStructureName = "{0}/merged_wPK_{1}.ct".format(resultsDir, args.safeName)
    
    # If there are pk pairs in the file, then write a second ct file with pk's included
    if pkPair:
        finalStructure.writeCT(finalStructureName)
    
    # Calculate low Shannon/SHAPE regions with expansions based on structure
    shannonShapeName = "{0}/shannonShape_{1}.pdf".format(resultsDir, args.safeName)
    
    lowSHAPEregions = mainShannonFunc(args.mapObj.origSHAPE, bpShannonEntropy, shannonShapeName, finalStructure)
    
    # Plot the arcs along with the Shannon/SHAPE reactivities
    arcFileName = "{0}/arcPlot_{1}.pdf".format(resultsDir, args.safeName)
    ensembleRNA_splitPlot(partitionPairing, initialStructure, pk=pkPair, outFile=arcFileName)
    
    # Export the structures of the low Shannon/SHAPE regions
    maxChar = len(str(lowSHAPEregions[-1][1]))
    
    # File for containing all regions
    ps_comb = "{0}/regions_{1}.ps".format(resultsDir, args.safeName)
    ps_write = open(ps_comb, "w")
    
    if args.pvclient:
        try:
            import pvclient
        except:
            print("PVclient failed to load")
    
    for i, j in lowSHAPEregions:
        # Define file names
        print(i, j, file=sys.stderr)
        ct_name = "{2}/regions/region_{3}_{0:0>{maxChar}}_{1:0>{maxChar}}.ct".format(i, j, resultsDir, args.safeName, maxChar=maxChar)
        ps_name = "{2}/regions/region_{3}_{0:0>{maxChar}}_{1:0>{maxChar}}.ps".format(i, j, resultsDir, args.safeName, maxChar=maxChar)
        pvclient_name = "{2}/regions/region_{3}_{0:0>{maxChar}}_{1:0>{maxChar}}".format(i, j, resultsDir, args.safeName, maxChar=maxChar)
        
        # Write new ct file
        x = finalStructure.cutCT(i, j)
        x.name = "region {0}-{1}, ".format(i, j) + args.safeName
        x.writeCT(ct_name)
        
        # Print diagnostic information for debugging
        print("CT region name:", x.name)
        print("Writing CT File:", ct_name)
        print("Structure Length:", len(x.seq))
        
        # Circle plotting functions
        tmpSHAPE = args.mapObj.origSHAPE[i-1:j]
        tmpZeros = np.zeros_like(tmpSHAPE)
        
        # Debugging: Sanity check before makeCircle
        print("Debugging before makeCircle call:")
        print(("- Length of structure for region:", len(x.pairList())))
        print(("- Start index:", i, "End index:", j))
        
        # File lines. A region with no base pairs makes the circle-plot sens/PPV
        # divide by zero (PyCircleCompareSF.makeCircle); guard it so one sparse
        # region can't abort the whole run (the region .ct is already written).
        try:
            lines = makeCircle(x, x, tmpZeros, tmpSHAPE, {'i': [], 'j': [], 'correl': []}, [], offset=i)
            w = open(ps_name, "w")
            w.write(lines)
            ps_write.write(lines)
            w.close()
        except Exception as e:
            print("Circle plot failed for region {0}-{1}: {2}".format(i, j, str(e)))
        
        if args.pvclient:
            try:
                pvclient.python_client(x, tmpSHAPE, i, pvclient_name)
            except:
                print("Structure drawing failed Region {0}-{1}".format(i, j))
    ps_write.close()
    
    runtime = "{0:.2f}".format(time.time() - startTime)
    print("\n", "#" * 51)
    print("#{0:^49}#".format("job finished: " + args.safeName))
    print("#{0:^49}#".format(time.strftime("%c")))
    print("#{0:^49}#".format("Total Runtime: " + runtime + " sec."))
    print("#" * 51)

def debug_print(message, **kwargs):
    print(("[DEBUG]:", message))
    for key, value in list(kwargs.items()):
        print(("  - {}: {}".format(key, value)))

def create_bpp2seq(mapObj, start, end, output_file, ssConstraints=None, dsConstraints=None):
    print(("Creating .bpp2seq file:", output_file))
    try:
        partner_map = {}
        if ssConstraints:
            for idx in ssConstraints:
                partner_map[idx] = 0
        if dsConstraints:
            for u, v in zip(dsConstraints[0], dsConstraints[1]):
                partner_map[u] = v
                partner_map[v] = u

        # Indices for the window, always starting from 1
        indices = list(range(1, end - start + 2))  # Since range is inclusive of start, make sure it starts at 1
        sequence_data = list(zip(indices, mapObj.seq[start-1:end], mapObj.shape[start-1:end]))

        has_constraints = len(partner_map) > 0

        with open(output_file, 'w') as f:
            for i, nucleotide, evidence in sequence_data:
                # EternaFold expects a positive "unpairedness potential"; map no-data
                # (ShapeMapper's -999 sentinel, any negative, or NaN) to -1.0, its
                # UNKNOWN_POTENTIAL marker, which the parser treats as "no evidence"
                # rather than folding against a garbage value. See issue #4.
                try:
                    ev = float(evidence)
                except (TypeError, ValueError):
                    ev = -1.0
                # -999/negative, NaN (ev != ev), or +inf (-inf is already < 0). +inf is
                # reachable via the --differentialFile fakeSHAPE overflow and would parse
                # as a real value that turns the partition posteriors into NaN.
                if ev < 0 or ev != ev or ev == float("inf"):
                    ev = -1.0
                
                if has_constraints:
                    partner = partner_map.get(i, -1)
                    line = "{0}\t{1}\tt1\t{2:.6f}\t{3}\n".format(i, nucleotide, ev, partner)
                else:
                    line = "{0}\t{1}\te1\t{2:.6f}\n".format(i, nucleotide, ev)
                f.write(line)
    except Exception as e:
        print(("Error in bpp2seq creation:", str(e)))

    print(("bpp2seq conversion completed:", output_file))

def convert_bpp2seq_to_pairprob(bps_file, pairprob_file):
    def find_max_position(bps_file):
        max_position = 0
        with open(bps_file, 'r') as infile:
            for line in infile:
                # Only check the first column for each line
                position = int(line.strip().split()[0])
                max_position = max(max_position, position)
        return max_position

    max_position = find_max_position(bps_file)
    
    with open(bps_file, 'r') as infile, open(pairprob_file, 'w') as outfile:
        # Write the header with the max position number
        outfile.write("{}\n".format(max_position))
        outfile.write("i\tj\t-log10(Probability)\n")
        
        # Read the entire bpp2seq file line by line
        for line in infile:
            # Split the line into components
            parts = line.strip().split()
            position = parts[0]
            nucleotide = parts[1]
            bindings = parts[2:]
            
            # Process each binding information
            for binding in bindings:
                # Extract the position and probability
                bound_pos, prob_str = binding.split(':')
                prob = float(prob_str)
                
                # Calculate -log10(probability)
                if prob > 0:
                    log_prob = -math.log10(prob)
                    # Write to the output file in the format: i\tj\t-log10(Probability)
                    outfile.write("{}\t{}\t{:.5f}\n".format(position, bound_pos, log_prob))

def clean_db_file(db_file):
    """Removes the first line from the .db file."""
    try:
        # Read the contents of the .db file
        with open(db_file, 'r') as infile:
            lines = infile.readlines()

        # Always remove the first line
        lines = lines[1:]

        # Write the cleaned data back to the .db file
        with open(db_file, 'w') as outfile:
            outfile.writelines(lines)
        
        print("Cleaned the first line from {0}".format(db_file))

    except Exception as e:
        print("Error cleaning {0}: {1}".format(db_file, str(e)))

def convert_db_to_ct(db_file, ct_file):
    """Converts a cleaned dot-bracket file to CT format."""
    clean_db_file(db_file)  # Clean the .db file by removing the first line before conversion
    try:
        # Check if dot2ct is in PATH
        dot2ct_exists = False
        try:
            # We run dot2ct with no args, it should fail with OSError if not found in PATH
            # Note: in Python 3, we can pass stdout/stderr to DEVNULL or PIPE
            devnull = open(os.devnull, 'w')
            subprocess.call(['dot2ct'], stdout=devnull, stderr=devnull)
            dot2ct_exists = True
            devnull.close()
        except OSError:
            pass

        if dot2ct_exists:
            subprocess.call(['dot2ct', db_file, ct_file])
            print("Converted {0} to {1} using dot2ct".format(db_file, ct_file))
        else:
            # Pure Python implementation fallback
            with open(db_file, 'r') as fh:
                lines = [line.strip() for line in fh.readlines() if line.strip()]
            if len(lines) < 2:
                raise ValueError("Dot-bracket file has fewer than 2 lines (needs sequence and structure)")
            sequence = lines[0].upper()
            db_string = lines[1]
            
            pairs = {}
            stack = []
            for idx, char in enumerate(db_string):
                if char == '(':
                    stack.append(idx)
                elif char == ')':
                    if stack:
                        left = stack.pop()
                        pairs[left] = idx
                        pairs[idx] = left
                    else:
                        pass # unmatched closing parenthesis
            
            N = len(sequence)
            with open(ct_file, 'w') as f:
                f.write("{0:6d} {1}\n".format(N, db_file))
                for i in range(1, N + 1):
                    nt = sequence[i - 1]
                    prev = i - 1
                    nxt = i + 1 if i < N else 0
                    partner = pairs.get(i - 1, -1) + 1  # 1-indexed, or 0 if unpaired
                    f.write("{0:5d} {1} {2:5d} {3:5d} {4:5d} {5:5d}\n".format(i, nt, prev, nxt, partner, i))
            print("Converted {0} to {1} using pure Python fallback".format(db_file, ct_file))
    except Exception as e:
        print("Error converting {0} to CT format: {1}".format(db_file, str(e)))

def ensembleRNA_splitPlot(dpObj, ctObj, pk=None, outFile="arcs.pdf"):
    
    def rgb_int2pct(rgbArr):
        out = []
        for rgb in rgbArr:
            out.append((rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0))
        return out
        
    x = dpObj
    y = ctObj
    
    # binning is in log10 scale
    #binning = [0.0,0.09691,0.5228,1.0,2.0]
    binning = [1.5228, 1.0, 0.5228, 0.09691, 0.0]
    # 3% 10% 30% 80% 100%
    
    alphaList = [0.7, 0.7, 0.7, 0.3]
    alphaList = [0.3, 0.7, 0.7, 0.7]
    #alphaList = [1.0, 1.0, 1.0, 1.0]
    #colorList  = ["red", "orange", "yellow", "green","blue", "violet"]
    
    # nat methods palett
    #colorList  = [(215, 25, 28), (253, 174, 97), (171, 221, 164), (43, 131, 186)]
    colorList  = [ (150,150,150), (255,204,0),  (72,143,205) ,(81, 184, 72)  ]
    
    # colorbrewer palett
    #colorList  = [ (43, 131, 186), (171, 221, 164), (253, 174, 97), (215, 25, 28)]
    colorList = rgb_int2pct(colorList)
    
    nucArr = []
    colors = []
    alpha  = []
    
    # bin the pairs by cutoff
    for i in range(0, len(binning)-1):
        
        probPairs = x.requireProb(binning[i],binning[i+1]).pairList()
        
        for pair in probPairs:
            
            temp = np.zeros_like(y.ct)
            temp[pair[0]-1] = pair[1]
            
            #tempCT = RNA.CT()
            #tempCT.pair2CT([pair],y.seq)
        
            #nucArr.append(tempCT.stripCT())
            nucArr.append(temp)
        
            #add a color from the choice list
            colors.append(colorList[i])
            alpha.append(alphaList[i])
    
    if pk:
        for pair in pk:
            temp = np.zeros_like(y.ct)
            temp[pair[0]-1] = pair[1]
            nucArr.append(temp)
            colors.append((0,0,0))
            alpha.append(0.8)
    #nucArr.append(y.stripCT())
    #colors.append("gray")
    
    arcplot(outPath=outFile, pairedNucArr=nucArr, arcColors=colors,seq=y.seq, alpha=alpha, maxDistance=None)


import os
import subprocess
import shutil
from multiprocessing import Pool


def _freshDir(dirname):
    """Create a clean output directory, removing any stale contents from a prior
    run so the downstream globs (mainAssemble '.dp', MasterModel '.ct') only ever
    see files produced by THIS run. Prevents cross-run / cross-parameter pollution.
    """
    if os.path.exists(dirname):
        shutil.rmtree(dirname)
    os.makedirs(dirname)


def _runShellCommand(cmd):
    """Run a single shell command to completion.

    Module-level (and therefore picklable) so it can be dispatched by a
    multiprocessing.Pool worker. Returns (cmd, returncode, stderr).
    """
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = process.communicate()
    # communicate() returns bytes on Python 3; decode so callers print clean text
    if err is not None and not isinstance(err, str):
        err = err.decode('utf-8', 'replace')
    return (cmd, process.returncode, err)


def _dispatchCommands(commands, nprocs):
    """Run independent shell commands concurrently across up to ``nprocs`` workers.

    The per-window fold/partition jobs are independent, so they are fanned out
    instead of being run one-at-a-time. Falls back to serial execution when
    ``nprocs`` <= 1 or there is a single command. The returned list of
    (cmd, returncode, stderr) tuples is in the same order as ``commands``, so
    callers can zip it back against their job queue. See issue #2.
    """
    if not commands:
        return []
    if nprocs and int(nprocs) > 1 and len(commands) > 1:
        pool = Pool(processes=min(int(nprocs), len(commands)))
        try:
            results = pool.map(_runShellCommand, commands)
        finally:
            pool.close()
            pool.join()
        return results
    return [_runShellCommand(c) for c in commands]


UF_VERSION = "2.1.0"
DEFAULT_ETERNAFOLD_PARAMS = '/opt/conda/envs/eternafold/lib/eternafold-lib/parameters/EternaFoldParams_PLUS_POTENTIALS.v1'


def _contrafoldCmd(fname, eternafoldParams, kappa, tail, constraints=False):
    """A ``contrafold predict`` command with a configurable params path and an
    optional chemical-mapping weight (--kappa; contrafold's own default is 1.0).
    ``tail`` is the already-formatted command suffix (a redirect or
    '--posteriors CUTOFF OUT'). With the default params path and kappa unset the
    string is identical to the previously hardcoded command."""
    kappaArg = " --kappa {0}".format(kappa) if kappa is not None else ""
    if constraints:
        return ("contrafold predict {0}.bpp2seq --constraints{1} "
                "--params {2} {3}").format(fname, kappaArg, eternafoldParams, tail)
    else:
        return ("contrafold predict {0}.bpp2seq --evidence --numdatasources 1{1} "
                "--params {2} {3}").format(fname, kappaArg, eternafoldParams, tail)


def generateAndRunFold(mapObj, usedms, constraints, dsConstraints, windowSize, stepSize, prefix, shapeSlope, shapeIntercept, nprocs, maxDist, eternafoldParams=DEFAULT_ETERNAFOLD_PARAMS, kappa=None):
    """
    Generates folded RNA structures for various segments, resolving conflicts to build a consensus structure.
    """
    print('Using EternaFold for structure prediction\n')

    dirname = "fold_" + prefix
    _freshDir(dirname)

    jobQueue1 = []
    rnaLength = len(mapObj.seq)

    # Determine if we have any constraints to apply
    has_const = False
    if constraints and len(constraints) > 0:
        has_const = True
    if dsConstraints and (len(dsConstraints.get(0, [])) > 0 or len(dsConstraints.get(1, [])) > 0):
        has_const = True

    debug_print("Initial RNA sequence processing", rna_length=rnaLength, window_size=windowSize, step_size=stepSize, has_constraints=has_const)

    if rnaLength - windowSize < 200:
        cut_i, cut_j = 1, rnaLength
        fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, cut_i, cut_j)
        genFiles(mapObj, constraints, dsConstraints, cut_i, cut_j, fname)

        foldCMD = _contrafoldCmd(fname, eternafoldParams, kappa, "> {0}.db".format(fname), constraints=has_const)
        jobQueue1.append((foldCMD, "{0}.db".format(fname), "{0}.ct".format(fname)))
    else:
        for i in range(1, rnaLength - windowSize, stepSize):
            cut_i, cut_j = i, i + windowSize - 1
            fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, cut_i, cut_j)
            genFiles(mapObj, constraints, dsConstraints, cut_i, cut_j, fname)

            foldCMD = _contrafoldCmd(fname, eternafoldParams, kappa, "> {0}.db".format(fname), constraints=has_const)
            jobQueue1.append((foldCMD, "{0}.db".format(fname), "{0}.ct".format(fname)))
            debug_print("Queued job for fold generation", file_name=fname, cut_range=(cut_i, cut_j))

        for i in [-100, -50, 50, 100]:
            cut5prime_j = windowSize + i
            fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, 1, cut5prime_j)
            genFiles(mapObj, constraints, dsConstraints, 1, cut5prime_j, fname)

            foldCMD = _contrafoldCmd(fname, eternafoldParams, kappa, "> {0}.db".format(fname), constraints=has_const)
            jobQueue1.append((foldCMD, "{0}.db".format(fname), "{0}.ct".format(fname)))
            debug_print("Queued 5' end job for fold generation", file_name=fname, cut_range=(1, cut5prime_j))

            cut3prime_i = rnaLength - windowSize + i
            fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, cut3prime_i, rnaLength)
            genFiles(mapObj, constraints, dsConstraints, cut3prime_i, rnaLength, fname)

            foldCMD = _contrafoldCmd(fname, eternafoldParams, kappa, "> {0}.db".format(fname), constraints=has_const)
            jobQueue1.append((foldCMD, "{0}.db".format(fname), "{0}.ct".format(fname)))
            debug_print("Queued 3' end job for fold generation", file_name=fname, cut_range=(cut3prime_i, rnaLength))

    # run the fold commands concurrently (each window is independent); honors --np
    foldResults = _dispatchCommands([job[0] for job in jobQueue1], nprocs)

    # convert successful windows to CT only after the pool has fully drained
    for (foldCMD, returncode, err), (_cmd, db_filename, ct_filename) in zip(foldResults, jobQueue1):
        if returncode != 0:
            print("Error executing command: ", foldCMD)
            print("Error details: ", err)
        else:
            print("Successfully executed command: ", foldCMD)
            convert_db_to_ct(db_filename, ct_filename)

    targetRNA = CT()
    targetRNA.pair2CT([], "".join(mapObj.seq))

    debug_print("Assembling target RNA from CT files", directory=dirname, prefix=prefix)

    targetFolderRNAs, baseCount = MasterModel_readAndRenumberAll(targetRNA, dirname, prefix)
    pairs = MasterModel_findOverlapPairs(targetFolderRNAs, baseCount)

    debug_print("Constructing master model structure", pair_count=len(pairs))

    masterModelStructure = CT()
    masterModelStructure.pair2CT(pairs, targetRNA.seq, 'ConsensusModel')

    return masterModelStructure
    
def generateAndRunPartition(mapObj, usedms, constraints, windowSize, stepSize, prefix, shapeSlope, shapeIntercept, nprocs, maxDist, eternafoldParams=DEFAULT_ETERNAFOLD_PARAMS, kappa=None, trimInterior=300):
    print('Using EternaFold for the partition function\n')

    dirname = "partition_" + prefix
    _freshDir(dirname)
    print("Created directory:", dirname)

    rnaLength = len(mapObj.seq)
    print("Initializing partition function calculation")
    print("Expected length of the sequence:", len(mapObj.seq))

    jobQueue1 = []

    def addJobToQueue(cut_i, cut_j, fname):
        print("Processing segment from {} to {}".format(cut_i, cut_j))
        create_bpp2seq(mapObj, cut_i, cut_j, "{0}.bpp2seq".format(fname))
        print("Generated files for:", fname)

        output_bps_file = "{0}/{1}.bps".format(dirname, fname)
        cutoff_value = "0.000001"

        # --evidence makes contrafold actually use the SHAPE/DMS reactivity column of the
        # .bpp2seq file. Without it the partition posteriors (and therefore the merged dot
        # plot, the 99% constraint pairs, and the Shannon-entropy/region analysis) are
        # computed sequence-only. See issue #1.
        foldCMD = _contrafoldCmd(fname, eternafoldParams, kappa, "--posteriors {0} {1}".format(cutoff_value, output_bps_file))
        jobQueue1.append(foldCMD)

    if rnaLength - windowSize < 200:
        cut_i, cut_j = 1, rnaLength
        fname = "{0}_{1}_{2}".format(prefix, cut_i, cut_j)
        addJobToQueue(cut_i, cut_j, fname)
    else:
        last_cut_j = 0
        for i in range(0, rnaLength - windowSize + 1, stepSize):
            cut_i = i + 1
            cut_j = min(i + windowSize, rnaLength)
            fname = "{0}_{1}_{2}".format(prefix, cut_i, cut_j)
            addJobToQueue(cut_i, cut_j, fname)
            last_cut_j = cut_j
        # the stepped loop can stop up to (stepSize-1) nt short of the 3' end;
        # add a final window anchored at the 3' end so no nucleotides are left
        # without partition coverage / pairing probability. See issue #5.
        if last_cut_j < rnaLength:
            cut_i = max(1, rnaLength - windowSize + 1)
            cut_j = rnaLength
            fname = "{0}_{1}_{2}".format(prefix, cut_i, cut_j)
            addJobToQueue(cut_i, cut_j, fname)

    # run the partition commands concurrently (each window is independent); honors --np
    for cmd, returncode, err in _dispatchCommands(jobQueue1, nprocs):
        if returncode != 0:
            print("Error executing command: ", cmd)
            print("Error details: ", err)
        else:
            print("Successfully executed command: ", cmd)

    bps_files = [f for f in os.listdir(dirname) if f.endswith('.bps')]
    if not bps_files:
        print("No .bps files were generated. Something might have gone wrong during execution.")
        return None

    print("Generated .bps files:", bps_files)

    for bps_file in bps_files:
        bps_filepath = os.path.join(dirname, bps_file)
        dp_filepath = bps_filepath.replace('.bps', '.dp')
        convert_bpp2seq_to_pairprob(bps_filepath, dp_filepath)
        print("Converted {} to {}".format(bps_file, dp_filepath))

    dpObject = mainAssemble(dirname, trim=trimInterior)
    print("dpObject length initialized to:", getattr(dpObject, 'length', "No length attribute found"))
    assert dpObject.length is not None, "dpObject length should not be None"

    return dpObject


def generateAndRunPartition_rinalmo(mapObj, prefix, nprocs, device="cuda"):
    print('Using RiNALMo (650M) RNA Language Model for partition function\n')

    dirname = "partition_" + prefix
    _freshDir(dirname)
    print("Created directory:", dirname)

    rnaLength = len(mapObj.seq)
    print("Initializing partition function calculation")
    print("Expected length of the sequence:", rnaLength)

    try:
        import torch
        import multimolecule
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError:
        print("[ERROR] PyTorch, Transformers, and MultiMolecule are required for RiNALMo.")
        sys.exit(1)

    print("Loading multimolecule/rinalmo-giga model on {0} in bfloat16...".format(device))
    model_name = "multimolecule/rinalmo-giga"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    windowSize = 150
    stepSize = 30

    if rnaLength - windowSize < 0:
        windows = [(1, rnaLength)]
    else:
        windows = []
        last_cut_j = 0
        for i in range(0, rnaLength - windowSize + 1, stepSize):
            cut_i = i + 1
            cut_j = min(i + windowSize, rnaLength)
            windows.append((cut_i, cut_j))
            last_cut_j = cut_j
        if last_cut_j < rnaLength:
            cut_i = max(1, rnaLength - windowSize + 1)
            cut_j = rnaLength
            windows.append((cut_i, cut_j))

    has_bos_eos = tokenizer.bos_token_id is not None
    start_idx = 1 if has_bos_eos else 0

    for cut_i, cut_j in windows:
        fname = "{0}_{1}_{2}".format(prefix, cut_i, cut_j)
        dp_filepath = os.path.join(dirname, fname + ".dp")
        win_seq = "".join(mapObj.seq[cut_i-1:cut_j])
        win_len = len(win_seq)

        print("Evaluating window {0}-{1}: {2}...".format(cut_i, cut_j, win_seq[:10]))

        tokens = tokenizer(win_seq, return_tensors="pt")
        input_ids = tokens["input_ids"].to(device)

        with torch.no_grad():
            outputs = model(input_ids, output_attentions=True)
            attentions = outputs.attentions

        layers_att = [layer[0].to(torch.float32).cpu().numpy() for layer in attentions]
        avg_layers = np.mean(layers_att, axis=0)
        avg_heads = np.mean(avg_layers, axis=0)

        end_idx = start_idx + win_len
        contact_map = avg_heads[start_idx:end_idx, start_idx:end_idx]
        contact_map = (contact_map + contact_map.T) / 2.0

        if contact_map.max() > 0:
            contact_map = contact_map / contact_map.max()

        with open(dp_filepath, 'w') as f:
            f.write("{0}\n".format(win_len))
            f.write("i\tj\t-log10(Probability)\n")
            for i in range(win_len):
                for j in range(i + 1, win_len):
                    prob = contact_map[i, j]
                    if prob > 1e-6:
                        log_prob = -math.log10(prob)
                        f.write("{0}\t{1}\t{2:.5f}\n".format(i + 1, j + 1, log_prob))

    # Assemble using mainAssemble. Since windowSize is 150 and stepSize is 30, we trim by 30.
    dpObject = mainAssemble(dirname, trim=30)
    print("dpObject length initialized to:", getattr(dpObject, 'length', "No length attribute found"))
    assert dpObject.length is not None, "dpObject length should not be None"

    return dpObject


def generateAndRunFold_rnastructure(mapObj, usedms, constraints, dsConstraints, windowSize, stepSize, prefix, shapeSlope, shapeIntercept, nprocs, maxDist):
    """RNAstructure (Fold) engine path -- the faithful SuperFold method.

    Unlike the EternaFold path, RNAstructure's ``Fold`` natively honors the
    reactivity restraint (``-sh``/``-dmsnt``), the maximum pairing distance
    (``-md``) and the hard-constraint file (``-C``). So the user ss/pk
    constraints AND the 99%-confident partition pairs that genFiles writes into
    ``{f}.const`` are actually applied here -- recovering the
    constrain-and-refold loop the EternaFold engine cannot express
    (issues #6/#7/#8). Reuses the shared windowing + MasterModel consensus.
    """
    print('Using RNAstructure (Fold) for structure prediction\n')

    dirname = "fold_" + prefix
    _freshDir(dirname)

    rnaLength = len(mapObj.seq)
    jobQueue1 = []

    def queueFold(cut_i, cut_j):
        fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, cut_i, cut_j)
        genFiles(mapObj, constraints, dsConstraints, cut_i, cut_j, fname)
        if usedms:
            cmd = "Fold {0}.seq {0}.ct -dmsnt {0}.shape -md {1} -C {0}.const -m 100 -w 0".format(fname, maxDist)
        else:
            cmd = "Fold {0}.seq {0}.ct -sh {0}.shape -sm {1} -si {2} -md {3} -C {0}.const -m 100 -w 0".format(fname, shapeSlope, shapeIntercept, maxDist)
        jobQueue1.append(cmd)

    if rnaLength - windowSize < 200:
        queueFold(1, rnaLength)
    else:
        for i in range(1, rnaLength - windowSize, stepSize):
            queueFold(i, i + windowSize - 1)
        for i in [-100, -50, 50, 100]:
            queueFold(1, windowSize + i)
            queueFold(rnaLength - windowSize + i, rnaLength)

    for cmd, returncode, err in _dispatchCommands(jobQueue1, nprocs):
        if returncode != 0:
            print("Error executing command: ", cmd)
            print("Error details: ", err)
        else:
            print("Successfully executed command: ", cmd)

    targetRNA = CT()
    targetRNA.pair2CT([], "".join(mapObj.seq))
    targetFolderRNAs, baseCount = MasterModel_readAndRenumberAll(targetRNA, dirname, prefix)
    pairs = MasterModel_findOverlapPairs(targetFolderRNAs, baseCount)
    masterModelStructure = CT()
    masterModelStructure.pair2CT(pairs, targetRNA.seq, 'ConsensusModel')
    return masterModelStructure


def generateAndRunPartition_rnastructure(mapObj, usedms, constraints, windowSize, stepSize, prefix, shapeSlope, shapeIntercept, nprocs, maxDist, trimInterior=300):
    """RNAstructure (partition + ProbabilityPlot) engine path.

    Computes Boltzmann base-pairing probabilities with the SHAPE/DMS restraint
    and the ``-md`` locality cutoff applied natively, emitting RNAstructure
    ``-log10`` dot-plot (.dp) files that the shared mainAssemble already reads.
    Adds explicit 5'/3' end windows (as upstream SuperFold does), which also
    avoids the partition 3' coverage gap of the EternaFold path (issue #5).
    """
    print('Using RNAstructure (partition) for the partition function\n')

    dirname = "partition_" + prefix
    _freshDir(dirname)

    rnaLength = len(mapObj.seq)
    partJobs = []
    ppJobs = []

    def queuePart(cut_i, cut_j):
        fname = "{0}/{1}_{2}_{3}".format(dirname, prefix, cut_i, cut_j)
        # partition takes no ds constraints (only ss); pass empty pairs like upstream
        genFiles(mapObj, constraints, {0: [], 1: []}, cut_i, cut_j, fname)
        if usedms:
            cmd = "partition {0}.seq {0}.pfs -dmsnt {0}.shape -md {1} -C {0}.const".format(fname, maxDist)
        else:
            cmd = "partition {0}.seq {0}.pfs -sh {0}.shape -sm {1} -si {2} -md {3} -C {0}.const".format(fname, shapeSlope, shapeIntercept, maxDist)
        partJobs.append(cmd)
        ppJobs.append("ProbabilityPlot {0}.pfs {0}.dp -t".format(fname))

    if rnaLength - windowSize < 200:
        queuePart(1, rnaLength)
    else:
        for i in range(1, rnaLength - windowSize, stepSize):
            queuePart(i, i + windowSize - 1)
        for i in [-100, -50, 50, 100]:
            queuePart(1, windowSize + i)
            queuePart(rnaLength - windowSize + i, rnaLength)

    # run all partition jobs, then convert each .pfs to a .dp via ProbabilityPlot
    for cmd, returncode, err in _dispatchCommands(partJobs, nprocs):
        if returncode != 0:
            print("Error executing command: ", cmd)
            print("Error details: ", err)
        else:
            print("Successfully executed command: ", cmd)
    for cmd, returncode, err in _dispatchCommands(ppJobs, nprocs):
        if returncode != 0:
            print("Error executing command: ", cmd)
            print("Error details: ", err)
        else:
            print("Successfully executed command: ", cmd)

    dpObject = mainAssemble(dirname, trim=trimInterior)
    return dpObject


def runCheck(engine='eternafold', eternafoldParams=DEFAULT_ETERNAFOLD_PARAMS):
    """
    Check that the external command-line tools required by the SELECTED engine
    are callable, plus DATAPATH. The EternaFold path uses contrafold + dot2ct;
    the RNAstructure path uses Fold/partition/ProbabilityPlot. DATAPATH is needed
    by BOTH (dot2ct on the EternaFold path also auto-loads the RNAstructure data
    tables). Previously this always demanded the RNAstructure folding binaries
    even on the EternaFold path, so an EternaFold-only machine aborted. See issue #3.
    """
    if engine == 'rnastructure':
        neededCmds = ["Fold", "partition", "ProbabilityPlot"]
    elif engine == 'rinalmo':
        neededCmds = ["contrafold"]
    else:
        neededCmds = ["contrafold", "dot2ct"]

    missing = []
    for each in neededCmds:
        try:
            devnull = open(os.devnull, 'w')
            subprocess.call([each], stdout=devnull, stderr=devnull)
            devnull.close()
        except OSError:
            if each == "dot2ct":
                print("Warning: dot2ct not found in PATH. Will use pure-Python fallback for dot-bracket to CT conversion.")
            else:
                missing.append(each)

    if missing:
        for each in missing:
            print("Program {0} not found in the path".format(each))
        print("...exiting")
        sys.exit(1)

    # Check if dot2ct is present to decide if DATAPATH is strictly required
    dot2ct_in_path = False
    try:
        devnull = open(os.devnull, 'w')
        subprocess.call(["dot2ct"], stdout=devnull, stderr=devnull)
        dot2ct_in_path = True
        devnull.close()
    except OSError:
        pass

    # DATAPATH is required by RNAstructure, and by the EternaFold path ONLY if using the external dot2ct binary.
    if engine == 'rnastructure' or (engine in ['eternafold', 'rinalmo'] and dot2ct_in_path):
        try:
            datapath = os.environ.get("DATAPATH")
            os.listdir(datapath)
        except:
            print("DATAPATH is not set (needed by dot2ct / RNAstructure)")
            print("...exiting")
            sys.exit(1)

    # the EternaFold path also needs its parameter file to exist
    if engine != 'rnastructure' and not os.path.isfile(eternafoldParams):
        print("EternaFold params file not found: {0}".format(eternafoldParams))
        print("(set --eternafoldParams to your EternaFoldParams_PLUS_POTENTIALS.v1)")
        print("...exiting")
        sys.exit(1)


def _runSignature(profileFile, params):
    """Stable hash used to name a run's output directory.

    Hashes the input file CONTENTS (so editing the input in place yields a new
    name, rather than the old behaviour of hashing only the path string) plus
    every output-affecting parameter, each separated by a NUL so distinct values
    can't run together. The engine is included, so an EternaFold run and an
    RNAstructure run on the same input no longer collide on the same output
    files. Falls back to the path string if the file can't be read.
    """
    m = hashlib.md5()
    try:
        with open(profileFile, 'rb') as fh:
            m.update(fh.read())
    except (IOError, OSError):
        m.update(str(profileFile).encode())
    for p in params:
        m.update(b"\x00")
        m.update(str(p).encode())
    return m.hexdigest()[:12]


def _warnInertFlags(o):
    """Warn when flags that only affect the RNAstructure engine are passed with
    --engine eternafold/rinalmo, where they currently have no effect.
    Note that for the rinalmo engine, ssRegion and pkRegion are supported."""
    if o.engine not in ['eternafold', 'rinalmo']:
        return
    inert = []
    if o.engine == 'eternafold':
        if o.ssRegion is not None:
            inert.append("--ssRegion")
        if o.pkRegion is not None:
            inert.append("--pkRegion")
    if o.maxPairingDist != 600:
        inert.append("--maxPairingDist")
    if not o.differentialFile and (o.SHAPEslope != 1.8 or o.SHAPEintercept != -0.6):
        inert.append("--SHAPEslope/--SHAPEintercept")
    if inert:
        sys.stderr.write(
            "WARNING: {0} {1} no effect on the {2} engine. Use --engine rnastructure for "
            "max-pairing-distance, or SHAPE pseudo-energy.\n".format(
                ", ".join(inert), "has" if len(inert) == 1 else "have", o.engine))


def _writeRunManifest(args, path):
    """Write full run provenance next to the outputs: the engine, every parameter,
    and md5 checksums of the input profile and (for the eternafold engine) the
    parameter file -- so any result can be traced to exactly how it was produced."""
    def _md5(p):
        try:
            with open(p, 'rb') as fh:
                return hashlib.md5(fh.read()).hexdigest()
        except (IOError, OSError):
            return "n/a"
    lines = [
        "UltraFold run manifest",
        "version:  {0}".format(UF_VERSION),
        "time:     {0}".format(time.strftime("%c")),
        "engine:   {0}".format(args.engine),
        "safeName: {0}".format(args.safeName),
        "input:    {0}  (md5 {1})".format(args.profileFile, _md5(args.profileFile)),
        "parameters:",
        "  DMS={0}  np={1}".format(args.DMS, args.np),
        "  partitionWindowSize={0}  partitionStepSize={1}".format(args.partitionWindowSize, args.partitionStepSize),
        "  foldWindowSize={0}  foldStepSize={1}".format(args.foldWindowSize, args.foldStepSize),
        "  maxPairingDist={0}  trimInterior={1}".format(args.maxPairingDist, args.trimInterior),
        "  SHAPEslope={0}  SHAPEintercept={1}".format(args.SHAPEslope, args.SHAPEintercept),
        "  ssRegion={0}  pkRegion={1}".format(args.ssRegion, args.pkRegion),
        "  differentialFile={0}  differentialSlope={1}".format(args.differentialFile, args.differentialSlope),
    ]
    if args.engine == 'eternafold':
        lines.append("  eternafoldParams={0}  (md5 {1})".format(args.eternafoldParams, _md5(args.eternafoldParams)))
        lines.append("  kappa={0}".format("default(1.0)" if args.kappa is None else args.kappa))
    with open(path, 'w') as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def parseArgs():
    
    def parseTXT(fIN):
        data = {}
        lineNum = 0
        for line in open(fIN, "r").readlines():
            x = line.rstrip().split()
            
            try:
                x = list(map(int,x))
            except:
                print("Unexpected character in {0}...exiting".format(fIN))
                return 0
            
            # initialize an array obj for the first line
            if lineNum == 0:
                for i in range(len(x)):
                    data[i] = [x[i]]
            
            # populate the array obj
            else:
                for i in range(len(x)):
                    data[i].append(x[i])
            
            lineNum += 1
        
        
        return data
    
    def shapeEnergy(x,slope,intercept):
        out = []
        for i in x:
            if i<-500:
                out.append(-999)
                continue
            if -500<i<0:i=0.0
            g = slope*np.log(i+1)+intercept
            out.append(g)
        return np.array(out)
    
    def differentialEnergy(x,a,b,zfactor):
        zfactor = np.array(zfactor)
        
        # set -inf and nan to non significant zfactors
        zfactor[np.isinf(zfactor)] = -999
        zfactor[np.isnan(zfactor)] = -999
        
        out = []
        for i in x:
            if i<-500:
                out.append(-999)
                continue
            #slow fit; linear so easy
            if i >= 0:
                g = a*i+b
            #slow case
            if i < 0:
                g = -999#c*i+d
                #c = abs(i)
                #if c > 0.2:
                #    g = -0.620*np.log(func(c,f1[0],f1[1],f1[2])/func(c,f2[0],f2[1],f2[2]))
                #else:
                #    g = 2.57275425027 * c + 0.0239
            out.append(g)
        out = np.array(out)
        # a 4-column differential file has no zfactor column -> keep all positions
        # (avoids a (N,) * (0,) broadcast error); otherwise mask by significance
        if zfactor.size == 0:
            return out
        return out * (zfactor > 0)
    
    def fakeSHAPE(shape,diff,slope,intercept):
        #shape_f,diff_fmap=(float(shape)),map(float(diff))
        #print shape
        out = []
        for i,j in zip(shape,diff):
            if i < -500 and j<-500:
                out.append(-999)
                continue
            if i < -500:
                g = j
            if j < -500:
                g = i
            if i >-500 and j>-500:
                g = i + j
            #out.append(g)
            val = np.exp( (g-intercept) / slope ) - 1.0
            if not np.isfinite(val):  # exp overflow -> no-data sentinel
                val = -999
            out.append(val)
        return out

    arg = argparse.ArgumentParser(description="UltraFold takes a windowing approach to break up the folding of large RNAs. Dividing the folding of a large RNA into smaller segments allows modern multi-core workstations to model RNA structures in a modest amount of clock-time. See README file for further details and file descriptions", epilog="UltraFold by George Stephenson - adaptation of SuperFold by Greggory M. Rice (gmr@unc.edu)")
    arg.add_argument('profileFile', type=str, help='Input profile.txt file for conversion to .bpp2seq')
    arg.add_argument('--DMS', action='store_true', default=False, help='Using DMS probing data generated by ShapeMapper 2.2 with --dms flag')
    arg.add_argument('--ssRegion', type=str, help='file containing forced single stranded regions')
    arg.add_argument('--pkRegion', type=str, help='text file containing pseudoknotted basepairs:\npaired nucleotides on each line seperated by whitespace. e.g.\n\n1 50(newline)2 49(newline)...')
    arg.add_argument('--np', type=int, default=2, help='number of processors to use, default:2')
    arg.add_argument('--SHAPEslope',type=float,default=1.8, help='SHAPE pseudofreeenergy slope, default:1.8')
    arg.add_argument('--SHAPEintercept',type=float,default=-0.6,help='SHAPE pseudofreeenergy intercept, default:-0.6')
    arg.add_argument('--differentialFile',type=str, help='.mapd file containing NMIA-1M6 calculated values')
    arg.add_argument('--differentialSlope',type=float,default=2.1,help='differential SHAPE slope, default:2.1')
    arg.add_argument('--trimInterior',type=int,default=300, help='number of nucleotides to trim to improve negative end effects during windowed folding, default:300')
    arg.add_argument('--partitionWindowSize',type=int,default=1200, help='length of the partition window size, default:1200')
    arg.add_argument('--partitionStepSize',type=int,default=100, help='spacing between partition windows, default:100')
    arg.add_argument('--foldWindowSize',type=int,default=3000, help='length of the Fold window size, default:3000')
    arg.add_argument('--foldStepSize',type=int,default=300, help='spacing between Fold windows, default:300')
    arg.add_argument('--maxPairingDist', type=int, default=600, help='Maximum pairing distance for partition and Fold, default:600')
    # PVclient structure drawing is OFF by default (it needs httplib2 + a reachable
    # PseudoViewer server). --pvclient opts in; --noPVclient is kept as a deprecated
    # alias so existing commands keep working. (v1.x had this inverted: drawing was on
    # by default and --noPVclient disabled it.)
    arg.add_argument('--pvclient', dest='pvclient', action='store_true', default=False,
                     help="Draw secondary structures via the PVclient PseudoViewer web service "
                          "(off by default; requires httplib2 and a reachable PseudoViewer server)")
    arg.add_argument('--noPVclient', dest='pvclient', action='store_false',
                     help="(deprecated; PVclient is off by default) do not draw PVclient structures")
    arg.add_argument('--engine', type=str, default='rinalmo', choices=['eternafold', 'rnastructure', 'rinalmo'],
                     help="folding/partition engine. 'rinalmo' (default): RiNALMo language model for partition, EternaFold for final structure. 'eternafold': EternaFold. 'rnastructure': RNAstructure.")
    arg.add_argument('--device', type=str, default='cuda',
                     help='Device to run RiNALMo on (e.g. cuda, cpu, cuda:0). default:cuda')
    arg.add_argument('--eternafoldParams', type=str, default=DEFAULT_ETERNAFOLD_PARAMS,
                     help='eternafold engine: path to the EternaFold parameter file '
                          '(default: %(default)s)')
    arg.add_argument('--kappa', type=float, default=None,
                     help="eternafold engine: weight on the SHAPE/DMS chemical-mapping "
                          "evidence (contrafold --kappa; contrafold's default is 1.0). "
                          "Unset keeps that default.")

    o = arg.parse_args()

    if o.engine == 'rinalmo':
        if o.partitionWindowSize == 1200:
            o.partitionWindowSize = 150
        if o.partitionStepSize == 100:
            o.partitionStepSize = 30
    
    # Convert profile file to map object
    mapfile = convertProfileToShapeMap(o.profileFile)
    o.mapObj = mapfile
    
    # Keep original logic for SHAPE handling
    o.mapObj.origSHAPE = np.array(o.mapObj.shape)

    if o.differentialFile:
        o.diffMapFile = shapeMAP(o.differentialFile)
        
        calcSHAPEenergy = shapeEnergy(mapfile.shape,o.SHAPEslope,o.SHAPEintercept)
        calcDiffEnergy  = differentialEnergy(o.diffMapFile.shape,o.differentialSlope,0,o.diffMapFile.zfactor)
        
        calcFakeShape   = fakeSHAPE(calcSHAPEenergy,calcDiffEnergy,o.SHAPEslope,o.SHAPEintercept)
        
        o.mapObj.shape = calcFakeShape
        
        #print o.diffMapFile.zfactor
    
    # read the constraint files
    
    # first the ss constraints
    try:
        ss = parseTXT(o.ssRegion)
        if ss == 0:
            sys.exit()
    except:
        if o.ssRegion is None: ss = {0:[]}
        else: sys.exit()

    o.ssConstraints = ss

    try:
        ds = parseTXT(o.pkRegion)
        if ds == 0:
            sys.exit()
        if len(ds[0]) != len(ds[1]):
            print("pkRegion file incorrectly formatted...exiting")
            sys.exit()
    except:
        if o.pkRegion is None: ds = {0:[], 1:[]}
        else: sys.exit()

    o.dsConstraints = ds
    
    # Concatenate constraints
    allConst = ss[0] + ds[0] + ds[1]
    o.allConstraints = allConst
    
    # Name the run's output dir by a stable signature of the input file CONTENTS
    # plus every output-affecting parameter (engine included) -- see _runSignature.
    
    o.safeName = os.path.basename(o.profileFile).split('.')[0] + "_" + _runSignature(o.profileFile, [
        o.engine, o.DMS, o.ssRegion, o.pkRegion,
        o.differentialFile, o.differentialSlope,
        o.foldWindowSize, o.foldStepSize,
        o.partitionWindowSize, o.partitionStepSize,
        o.maxPairingDist, o.trimInterior,
        o.SHAPEslope, o.SHAPEintercept,
        o.eternafoldParams, o.kappa,
    ])

    _warnInertFlags(o)

    return o


def convertProfileToShapeMap(profileFile):
    # Load the map file considering no headers, so just plain reading
    profileData = pd.read_csv(profileFile, sep=r'\s+', header=None, names=['Position', 'Norm_profile', 'Std_err', 'Sequence'])

    # Debugging: Print the column names to verify they are read correctly
    print(("Columns available in profile data: ", profileData.columns.tolist()))

    mapObj = shapeMAP(None)
    mapObj.ntNum = list(map(int, profileData['Position'].tolist()))
    mapObj.seq = list(profileData['Sequence'].apply(lambda x: x.upper().replace('T', 'U')))
    mapObj.shape = list(map(float, profileData['Norm_profile'].tolist()))
    mapObj.stdErr = list(map(float, profileData['Std_err'].tolist()))

    return mapObj


def genFiles(mapObj, ssConstraints, dsConstraints, ntStart, ntEnd, fName):
    def shapeFile(SHAPEdata, fOUT):
        """
        Writes a .SHAPE file compatible with RNAstructure
        """
        with open(fOUT, "w") as w:
            for i, shape_value in enumerate(SHAPEdata):
                w.write("{0}\t{1}\n".format(i + 1, shape_value))
        return fOUT
        
    def seqFile(sequence, fOUT, name=None):
        """
        Write a seq file compatible with RNAstructure format
        """
        if not name:
            name = str(fOUT)
        with open(fOUT, "w") as w:
            w.write(";\n\n{0}\n\n".format(name))
            for i, nucleotide in enumerate(sequence):
                w.write(nucleotide)
                if (i + 1) % 50 == 0:
                    w.write("\n")
                elif (i + 1) % 10 == 0:
                    w.write(" ")
            w.write("1\n")
        return fOUT
    
    def constraintFile(ssConstraint, dsConstraint, fOUT):
        """
        Writes a constraint file compatible with RNAstructure
        """
        with open(fOUT, "w") as w:
            w.write("DS:\n-1\nSS:\n")
            for const in ssConstraint:
                w.write("{0}\n".format(const))
            w.write("-1\nMod:\n-1\nPairs:\n")
            for i, j in zip(dsConstraint[0], dsConstraint[1]):
                w.write("{0} {1}\n".format(i, j))
            w.write("-1 -1\nFMN:\n-1\nForbids:\n-1 -1\nMicroarray Constraints:\n0\n")
        return fOUT
    
    # Renumber constraints
    renumSS = [i - (ntStart - 1) for i in ssConstraints if ntStart <= i <= ntEnd]
    renumDS = {0: [], 1: []}

    for i, j in zip(dsConstraints[0], dsConstraints[1]):
        if ntStart <= i <= ntEnd and ntStart <= j <= ntEnd:
            renumDS[0].append(i - (ntStart - 1))
            renumDS[1].append(j - (ntStart - 1))
        elif ntStart <= j <= ntEnd:
            renumSS.append(j - (ntStart - 1))
        elif ntStart <= i <= ntEnd:
            renumSS.append(i - (ntStart - 1))
    
    renumSS.sort()

    # Generate necessary files
    shapeFile(mapObj.shape[ntStart - 1:ntEnd], fName + ".shape")
    seqFile(mapObj.seq[ntStart - 1:ntEnd], fName + ".seq", name=fName)
    constraintFile(renumSS, renumDS, fName + ".const")

    # Create the .bpp2seq file for EternaFold
    create_bpp2seq(mapObj, ntStart, ntEnd, fName + ".bpp2seq", ssConstraints=renumSS, dsConstraints=renumDS)
    

def mainAssemble(folderPath, trim=300):
    print("Assembling dotPlot objects from folder:", folderPath)

    targetDP = {}
    dp_files = sorted([f for f in os.listdir(folderPath) if f.endswith('.dp')])

    if not dp_files:
        print("No .dp files found in directory:", folderPath)
        return dotPlot()  # Assuming the dotPlot can be initialized without arguments

    numFiles = len(dp_files)
    print("Number of .dp files found:", numFiles)

    for num, dpFileName in enumerate(dp_files, start=1):
        print("Reading file {}/{}: {}".format(num, numFiles, dpFileName))
        dp = dotPlot(os.path.join(folderPath, dpFileName))

        start = int(dpFileName.split("_")[-2])
        end = int(dpFileName.split("_")[-1].split(".")[0])
        targetDP[(start, end)] = dp

    if not targetDP:
        print("Error: No valid dp files were loaded.")
        return dotPlot()  # Assuming the dotPlot can be initialized without arguments

    # Single window spans the whole RNA (1..rnaLength); trimming/merging it would
    # discard real terminal data. Return it untrimmed (restores the upstream
    # SuperFold guard lost here). Reachable for any RNA shorter than one window
    # (e.g. partitionWindowSize 1200 -> any RNA < ~1400 nt).
    if len(targetDP) == 1:
        return targetDP[list(targetDP.keys())[0]]
    
    firstDP = min(list(targetDP.keys()), key=lambda x: x[0])[0]
    lastDP = max(list(targetDP.keys()), key=lambda x: x[1])[1]
    print("First DP start:", firstDP)
    print("Last DP end:", lastDP)

    # Initialize the dotPlot without any unspecified arguments
    finalDP = dotPlot()  # Assume simple initialization, check class definition if different

    # If necessary, manually set 'length'
    if hasattr(finalDP, 'length'):
        finalDP.length = lastDP
    else:
        print("Warning: finalDP object does not have a 'length' attribute.")

    print("Initialized finalDP with expected length:", lastDP)
    
    coverage = []

    print("Trimming and resorting...")
    
    for dpKey in list(targetDP.keys()):
        print("Processing window from {} to {}".format(*dpKey))
        dp = targetDP[dpKey]
        
        if dpKey[0] == firstDP:
            dp = dp.trimEnds(trim, which='3prime')
            coverage.append((dpKey[0], dpKey[1] - (trim - 1)))
        elif dpKey[1] == lastDP:
            dp = dp.trimEnds(trim, which='5prime')
            coverage.append((dpKey[0] + (trim - 1), dpKey[1]))
        else:
            dp = dp.trimEnds(trim)
            coverage.append((dpKey[0] + (trim - 1), dpKey[1] - (trim - 1)))

        dp.dp['i'] += dpKey[0] - 1
        dp.dp['j'] += dpKey[0] - 1

        finalDP.dp['i'] = np.append(finalDP.dp['i'], dp.dp['i'])
        finalDP.dp['j'] = np.append(finalDP.dp['j'], dp.dp['j'])
        finalDP.dp['logBP'] = np.append(finalDP.dp['logBP'], dp.dp['logBP'])

    print("Coverage details:", coverage)
    
    finalDP = concatonateDP(finalDP, coverage)
    print("Assembly complete. Final coverage reported.")
    return finalDP


def concatonateDP(dpObj, coverage):
    """
    merges duplicate entries in a dp file by averaging
    """
    def calcCoverage(i, j, coverage):
        # Count how many windows actually cover BOTH ends of the pair. The old
        # "if j-i >= 600: return 500" shortcut returned a bogus constant for
        # long-range pairs, dividing their summed probability by 500 and crushing
        # them by orders of magnitude. Use the real coverage instead. See issue #5.
        n = 0
        for a, b in coverage:
            if a <= i <= b and a <= j <= b:
                n += 1
        return n
        
    dpObj = dpObj.requireProb(2)
    
    # make a shortcut
    dp = dpObj.dp
    
    # convert logBP to probability space
    probs = 10**( -dp['logBP'] )
    
    import pandas as pd
    df = pd.DataFrame({
        'i': dp['i'].astype(int),
        'j': dp['j'].astype(int),
        'prob': probs
    })
    
    print("merging dotplots via pandas groupby...")
    # group by and sum probabilities
    grouped = df.groupby(['i', 'j'])['prob'].sum().reset_index()
    
    # sort by i, then j for consistency
    grouped = grouped.sort_values(by=['i', 'j']).reset_index(drop=True)
    
    fullSize = len(grouped)
    outObj        = dotPlot()
    outObj.length = dpObj.length
    outObj.name   = dpObj.name
    
    outObj.dp['i'] = grouped['i'].values.astype(float)
    outObj.dp['j'] = grouped['j'].values.astype(float)
    
    # Calculate coverage
    coverages = np.array([calcCoverage(int(i), int(j), coverage) for i, j in zip(outObj.dp['i'], outObj.dp['j'])])
    outObj.dp['coverage'] = coverages.astype(float)
    
    # Average the probabilities using calculated coverages
    avg_probs = grouped['prob'].values / np.where(coverages > 0, coverages, 1.0)
    avg_probs = np.clip(avg_probs, 1e-10, 1.0)
    
    outObj.dp['logBP'] = -np.log10(avg_probs)
    print("DONE!")
    
    return outObj
    

def progress(num,outof):
    num = float(num)
    outof = float(outof)
    width = 30
    line = '['
    
    meter =  ''.join(['=']*int(num/outof*width)) + ''.join([' ']*int((outof-num)/outof*width))
    line += meter[:width-4]
    line += ']'
    
    line += ' %s / %s' % (int(num),int(outof))
    if num == 1:
        sys.stdout.write(line)
    elif num==outof:
        sys.stdout.write('\r'+line)
        sys.stdout.flush()
        sys.stdout.write("\n")
    else:
        sys.stdout.write('\r'+line)
        sys.stdout.flush()


def MasterModel_readAndRenumberAll(targetCT,folder, prefix):
    """go through the folder of ct files
       read and renumber them in the context
       of the big sequence"""
    targetCTfiles = []
    
    #initialize bp overlap object
    #stores how many times particular base is possible
    bpoverlap = np.zeros(len(targetCT.ct))
    
    for i in os.listdir(folder):
        # skip non-ct files
        if i[-2:] != 'ct': continue
        
        # check file prefix
        checkLen = len(prefix)
        if i[:checkLen] != prefix: continue
        
        #load the fold
        loadedCT = CT(folder+"/"+i)
        #renumber it in context of the target genome
        paddedFold,pos = padCT(loadedCT,targetCT,giveAlignment=True)
        
        #add one to each position if it is contained in
        #the aligned ct
        for i in range(pos,pos+len(loadedCT.ct)):
            bpoverlap[i]+=1
        
        #add it to the array
        targetCTfiles.append(paddedFold)
    
    return targetCTfiles, bpoverlap

def MasterModel_findOverlapPairs(ctObjectList, baseCount):
    """
    Analyze CT objects to find consensus base pairs, emphasizing pairs appearing in overlapping windows.
    :param ctObjectList: List of CT objects containing folding information.
    :param baseCount: Expected base count for each nucleotide.
    :return: List of consensus base pairs (i, j).
    """
    bpairs = {}
    debug_print("Starting overlap pair analysis")

    for rna in ctObjectList:
        for nuc in range(len(rna.ct)):
            if rna.ct[nuc] == 0:
                continue
            i, j = nuc + 1, rna.ct[nuc]
            if j < i:
                continue
            if (i, j) not in bpairs:
                bpairs[(i, j)] = 0
            bpairs[(i, j)] += 1

    overlap_threshold = 0.5
    outpairs = {}

    for key in list(bpairs.keys()):
        i, j = key
        min_base_count = min(baseCount[i - 1], baseCount[j - 1])
        if min_base_count > 0 and (bpairs[key] / float(min_base_count)) > overlap_threshold:
            outpairs[key] = bpairs[key]

    debug_print("Completed overlap pair analysis", outpairs_found=len(outpairs))
    return list(outpairs.keys())

############################
# SHANNON SHAPE SEARCH FUNCTIONS
############################

def mainShannonFunc(shapeReact, shannonEntropy, saveName, ctStruct):
    
    def findTransitions(react, cutoff):
        transitions = []
        prev = 1
        for i in range(0, len(react)):
            curr = (react[i] > cutoff)
            if np.isnan(react[i]):
                curr = True
            if curr != prev:
                transitions.append((i, curr))
                prev = curr
        print(("[DEBUG] Transitions found:", transitions))
        return transitions

    def cullTransitions(transitions, minLength):
        # findTransitions returns [] for flat / all-NaN reactivity; guard the
        # empty/single case so the trailing transitions[-1] access can't IndexError.
        if len(transitions) <= 1:
            return list(transitions)
        dist = []
        culled = []
        skip = False
        for i in range(len(transitions) - 1):
            dist.append(transitions[i + 1][0] - transitions[i][0])
        for i, distance in enumerate(dist):
            if skip:
                skip = False
                continue
            if distance < minLength:
                skip = True
                print(("[DEBUG] Culling transition at index", i, 
                      "due to minimum length requirement. Distance:", distance))
                continue
            culled.append(transitions[i])
        culled.append(transitions[-1])
        print(("[DEBUG] Culled Transitions:", culled))
        return culled

    def selectCutsites(trans1, trans2, seqLength, minlength=40):
        def genStretch(shortlist, seqLength, high=True):
            addnums = 1 - abs(shortlist[0][1])
            if not high:
                addnums = abs(addnums - 1)
            addList = []
            for i in range(0, seqLength + 1):
                if addnums:
                    addList.append(i)
                else:
                    addList.append(0)
                for j in shortlist:
                    if j[0] == i:
                        addnums = abs(j[1])
                        if not high:
                            addnums = abs(1 - j[1])
            print(("[DEBUG] Generated stretch list for high={}: {}".format(high, addList)))
            return addList
        
        t1 = np.array(genStretch(trans1, seqLength, high=False))
        t2 = np.array(genStretch(trans2, seqLength, high=False))
        
        combined = (t1 * t2) > 0
        transitions = cullTransitions(findTransitions(combined, 0.5), minlength)
        culled_combined = genStretch(transitions, seqLength)
        print(("[DEBUG] Final combined cutsites derived:", culled_combined))
        
        return culled_combined

    def movingWindow(dataIn, degree):
        out = np.zeros(len(dataIn))
        dataIn = np.array(dataIn)
        dataIn[dataIn < -500] = np.nan
        for i in range(degree, len(dataIn) - degree):
            sele = dataIn[i - degree:i + degree + 1]
            mask = np.isfinite(sele)
            if np.any(mask):
                out[i] = np.median(sele[mask])
        for i in range(degree):
            out[i] = float(out[degree])
        for i in range(len(dataIn) - degree, len(dataIn)):
            out[i] = float(out[len(dataIn) - degree - 1])
        print(("[DEBUG] Moving window results:", out))
        return out

    print("[INIT] Starting mainShannonFunc")
    shannonUnscaled = shannonEntropy
    shapeUnscaled = shapeReact

    shape = movingWindow(shapeUnscaled, 25)
    shannon = movingWindow(shannonUnscaled, 25)

    mask2 = np.isfinite(shape)
    shapeTrans = findTransitions(shape, np.median(shape[mask2]) / 1)
    shannonTrans = findTransitions(shannon, np.median(shannon))

    shape_culled = cullTransitions(shapeTrans, 10)
    shannon_culled = cullTransitions(shannonTrans, 10)

    a = np.array(selectCutsites(shape_culled, shannon_culled, len(shape)))
    b = a > 0

    print("####### shannonShapeTransitions #######")
    regions = findTransitions(b, 0.5)

    x = np.linspace(0, len(shape), len(shape))
    fig = plt.gcf()
    fig.set_size_inches(24, 7)
    pdf = PdfPages(saveName)
    plt.subplots_adjust(left=0.05, right=0.95, bottom=0.06, top=0.98)
    ax = plt.subplot(111)

    plt.xlabel('Nucleotide', fontsize=10)
    plt.ylabel('Shannon entropy', fontsize=10)
    plt.setp(ax.get_xticklabels(), fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    majLoc = MultipleLocator(500)
    minorLoc = MultipleLocator(100)
    yMajLoc = MultipleLocator(0.1)
    YminorLoc = MultipleLocator(0.05)
    yMajLoc2 = MultipleLocator(0.1)
    YminorLoc2 = MultipleLocator(0.05)
    ax.xaxis.set_major_locator(majLoc)
    ax.xaxis.set_minor_locator(minorLoc)
    ax.yaxis.set_major_locator(yMajLoc)
    ax.yaxis.set_minor_locator(YminorLoc)

    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.spines['left'].set_color('none')

    plt.ylim(0, 2)
    plt.xlim(0, 5000)

    lowShannonLowSHAPE = plt.fill_between(list(range(len(b))), b * 3.0, 0, alpha=0.2, color='blue', label="Low Shannon low SHAPE")
    
    plt.plot(x, np.median(shannon) * np.ones(len(x)), color='y')
    shannonPlot = plt.fill_between(x, shannon, np.zeros_like(shannon), facecolor='brown', interpolate=True, label="Shannon")

    ax2 = ax.twinx()
    shape_med = np.median(shape[mask2])
    shapeForPlotting = shape[:]
    for i in range(len(shapeForPlotting)):
        if np.isnan(shapeForPlotting[i]):
            shapeForPlotting[i] = shape_med

    shapePlot = ax2.fill_between(x, shapeForPlotting, shape_med, facecolor='black', interpolate=True, label="SHAPE")
    
    plt.ylabel('SHAPE reactivity')
    plt.ylim(-1, 1)
    plt.legend([lowShannonLowSHAPE, shapePlot, shannonPlot], ["Low SHAPE low Shannon", "SHAPE", "Shannon"], loc=2)
    ax2.yaxis.set_major_locator(yMajLoc2)
    ax2.yaxis.set_minor_locator(YminorLoc2)
    
    pdf.savefig(dpi=300, transparent=True)
    plt.xlim(5000, len(x))
    pdf.savefig(dpi=300, transparent=True)
    plt.xlim(0, len(x))
    pdf.close()
    plt.savefig(saveName, dpi=300, transparent=True)

    n = 0
    regionPair = []

    try:
        if len(regions) > 0 and regions[0][1] == False:
            if regions[0][0] != 0:
                regionPair.append([1, regions[0][0]])
            n = 1

        for i in range(n, len(regions) - n, 2):
            regionPair.append([regions[i][0], regions[i + 1][0]])

        if len(regions) > 0 and regions[-1][1] == True:
            regionPair.append([regions[-1][0], len(shape)])

    except Exception as e:
        print("[ERROR] An exception occurred while defining regions:", str(e))
        regionPair.append([1, len(shape)])

    # no transitions found (flat / all-NaN reactivity) -> treat the whole RNA as
    # one region so the caller never receives an empty list
    if not regionPair:
        regionPair.append([1, len(shape)])

    print("Unexpanded regions:")
    for i, j in regionPair:
        print(i, "-", j)

    allPair = ctStruct.pairList()
    expandedRegion = []

    for i, j in regionPair:
        new_i, new_j = i, j
        print("[EXPAND] Expanding region:", i, "-", j)

        for k, l in allPair:
            if k < i and l > i:
                if k < new_i:
                    new_i = k
                if l > new_j:
                    new_j = l
            if k < j and l > j:
                if k < new_i:
                    new_i = k
                if l > new_j:
                    new_j = l
            print("[DEBUG] Checked pair ({}, {}). Updated range: {}-{}".format(k, l, new_i, new_j))

        expandedRegion.append((new_i, new_j))

    print("Expanded regions:")
    for i, j in expandedRegion:
        print(i, "-", j)

    return expandedRegion
    


if __name__ == '__main__':
    main()
