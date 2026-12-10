# NX Open (Python) journal for Simcenter 3D 2406 - run by run_journal.exe (see nx_models/__init__.py).
# For each model variant: open the COPIED .sim, edit beam expressions, update the FEM,
# change the 2D mesh element size, write the SAMCEF solver input file, save, close.
import glob, json, os, time, traceback
import NXOpen
import NXOpen.CAE

CFG = json.load(open(os.environ["TOPOL_STUDY_NX_CONFIG"], encoding="utf-8"))
LOGFILE = CFG["log"]

def log(msg):
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + str(msg) + "\n")

def norm(p):
    return os.path.normcase(os.path.abspath(p))

def loaded_paths(session):
    out = []
    for p in session.Parts:
        try:
            out.append(p.FullPath)
        except Exception:
            pass
    return out

def check_isolation(session, vdir):
    """Abort if a part with the same name as one of our copies was loaded from elsewhere."""
    local = {f.lower() for f in os.listdir(vdir)}
    for fp in loaded_paths(session):
        if os.path.basename(fp).lower() in local and not norm(fp).startswith(norm(vdir)):
            raise RuntimeError("Loaded from outside the variant folder (originals protected): " + fp)

def find_part(session, name):
    for p in session.Parts:
        try:
            if os.path.basename(p.FullPath).lower() == name.lower():
                return p
        except Exception:
            pass
    return None

def show(session, part):
    session.Parts.SetActiveDisplay(part, NXOpen.DisplayPartOption.AllowAdditional,
                                   NXOpen.PartDisplayPartWorkPartOption.UseLast)

def process(session, v):
    res = {"id": v["id"], "ok": False, "dat": None, "meshes": [], "update_errors": None}
    vdir = v["dir"]
    session.Parts.LoadOptions.ComponentLoadMethod = NXOpen.LoadOptions.LoadMethod.FromDirectory
    sim_part, st = session.Parts.OpenActiveDisplay(os.path.join(vdir, v["sim"]),
                                                   NXOpen.DisplayPartOption.AllowAdditional)
    try:
        st.Dispose()
    except Exception:
        pass
    check_isolation(session, vdir)
    res["loaded_parts"] = loaded_paths(session)
    fem_part = sim_part.FemPart

    # ---- geometry: expressions in the master part ----
    if v["expressions"]:
        prt = find_part(session, v["prt"])
        if prt is None:
            prt, st = session.Parts.Open(os.path.join(vdir, v["prt"]))
            try:
                st.Dispose()
            except Exception:
                pass
        check_isolation(session, vdir)
        try:
            prt.LoadThisPartFully()
        except Exception:
            pass
        show(session, prt)
        for name, rhs in v["expressions"].items():
            e = prt.Expressions.FindObject(name)
            if e.RightHandSide.replace(" ", "") != rhs.replace(" ", ""):
                prt.Expressions.Edit(e, rhs)
                log("  %s: %s = %s" % (v["id"], name, rhs))
        mark = session.SetUndoMark(NXOpen.Session.MarkVisibility.Invisible, "topol_study update")
        res["update_errors"] = session.UpdateManager.DoUpdate(mark)

    # ---- FEM: update + mesh size ----
    show(session, fem_part)
    fe = fem_part.BaseFEModel
    if v["expressions"]:
        fe.UpdateFemodel()
    unit = fem_part.UnitCollection.FindObject("MilliMeter")
    edited = 0
    for mesh in fe.MeshManager.GetMeshes():
        tname = type(mesh).__name__
        info = {"name": getattr(mesh, "Name", "?"), "type": tname}
        if "2d" in tname.lower() and v.get("element_size_mm"):
            b = fe.MeshManager.CreateMesh2dBuilder(mesh)
            try:
                used, errs = None, []
                for prop in v["mesh_property"]:
                    try:
                        b.PropertyTable.SetBaseScalarWithDataPropertyValue(
                            prop, "%g" % v["element_size_mm"], unit)
                        used = prop
                        break
                    except Exception as exc:
                        errs.append("%s: %s" % (prop, exc))
                if used is None:
                    raise RuntimeError("no element-size property accepted: %s" % errs)
                b.CommitMesh()
                edited += 1
                info["element_size_mm"] = v["element_size_mm"]
                info["property"] = used
            finally:
                b.Destroy()
        res["meshes"].append(info)
    log("  %s: meshes %s" % (v["id"], res["meshes"]))
    if v.get("element_size_mm") and edited == 0:
        raise RuntimeError("No 2D mesh found to edit (types: %s)" % [m["type"] for m in res["meshes"]])

    # ---- write SAMCEF input deck ----
    show(session, sim_part)
    simu = sim_part.Simulation
    sol = None
    for s in simu.Solutions:
        if v["solution"] is None or s.Name == v["solution"]:
            sol = s
            break
    if sol is None:
        sol = simu.ActiveSolution
    res["solution"] = sol.Name
    t0 = time.time() - 2
    try:
        sol.Solve(NXOpen.CAE.SimSolution.SolveOption.WriteSolverInputFile,
                  NXOpen.CAE.SimSolution.SetupCheckOption.CompleteCheckAndOutputErrors)
    except Exception as exc:
        log("  Solve(WriteSolverInputFile) failed (%s), trying SolveChainOfSolutions" % exc)
        mgr = NXOpen.CAE.SimSolveManager.GetSimSolveManager(session)
        mgr.SolveChainOfSolutions([sol], NXOpen.CAE.SimSolution.SolveOption.WriteSolverInputFile,
                                  NXOpen.CAE.SimSolution.SetupCheckOption.CompleteCheckAndOutputErrors,
                                  NXOpen.CAE.SimSolution.SolveMode.Foreground)
    for _ in range(120):
        dats = [d for d in glob.glob(os.path.join(vdir, "*.dat")) if os.path.getmtime(d) >= t0]
        if dats:
            break
        time.sleep(1)
    if not dats:
        raise RuntimeError("Solver input file (.dat) not written in " + vdir)
    res["dat"] = max(dats, key=os.path.getmtime)

    session.Parts.SaveAll()
    res["ok"] = True
    return res

def main():
    session = NXOpen.Session.GetSession()
    log("NX journal start, %d variant(s)" % len(CFG["variants"]))
    for v in CFG["variants"]:
        out = os.path.join(v["dir"], "nx_result.json")
        try:
            res = process(session, v)
        except Exception:
            res = {"id": v["id"], "ok": False, "error": traceback.format_exc()}
            log("  %s FAILED:\n%s" % (v["id"], res["error"]))
        finally:
            try:
                session.Parts.CloseAll(NXOpen.BasePart.CloseModified.CloseModified, None)
            except Exception:
                pass
        json.dump(res, open(out, "w", encoding="utf-8"), indent=2)
        log("  %s -> %s" % (v["id"], "OK " + str(res.get("dat")) if res.get("ok") else "FAILED"))
    log("NX journal end")

main()
