################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

from ...Common.Utilities import elineno
from ...Common.ValidParameters import makeValidWorkGroups
from ..Utilities import reject

def validateWorkGroup(solution: dict):
    assert "WorkGroup" in solution, elineno()
    validWorkGroups = makeValidWorkGroups()
    assert solution["WorkGroup"] in validWorkGroups, elineno()
    return True

def rejectUnlistedWorkGroup(workGroup: list, solution, printSolutionRejectionReason: bool = True) -> bool:
    """
    Reject a solution whose WorkGroup is not in the validParameters registry.

    The WorkGroup is passed on its own. The solution is read only if the WorkGroup is not
    listed. Returns True if the solution is rejected, False otherwise.
    """
    if workGroup in makeValidWorkGroups():
        return False
    return reject(solution.getAttributes(), printSolutionRejectionReason,
                  "WorkGroup %s (%u threads) is not a valid WorkGroup"
                  % (workGroup, workGroup[0] * workGroup[1] * workGroup[2]))
