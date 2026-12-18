"""Pack the authored kitchen with its original room, robot, table and texture dependencies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from pxr import Sdf, Usd, UsdPhysics, UsdUtils

root = Path(__file__).resolve().parents[1]
entry = root / "scene/kitchen.usda"
destination = root / "review/kitchen.usdz"
stage = Usd.Stage.Open(str(entry))
assert stage and not stage.GetCompositionErrors()
with TemporaryDirectory() as directory:
    flat = stage.Flatten()
    # Some collected assets name the standard NVIDIA shader by basename. Use
    # the project's shipped copy so this package can resolve it away from Kit.
    mdl = root.parent / "classroom_scene/assets/nvidia/table_metal_stainless_a03/simready_usd/source_assets/OmniPBR.mdl"
    assert mdl.is_file()
    UsdUtils.ModifyAssetPaths(flat, lambda path: str(mdl) if path == "OmniPBR.mdl" else path)
    layer = Path(directory) / "kitchen.usdc"
    assert flat.Export(str(layer))
    assert not UsdUtils.ComputeAllDependencies(str(layer))[2]
    package = Path(directory) / "kitchen.usdz"
    assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(layer)), str(package))
    reopened = Usd.Stage.Open(str(package))
    assert reopened and not reopened.GetCompositionErrors()
    assert not UsdUtils.ComputeAllDependencies(str(package))[2]
    for path in ("KitchenFrame/RobotDock/L1/SDKModel", "KitchenFrame/Items/Fridge/Hinge", "KitchenFrame/RetainedFixtures/Workstations/CuttingBoard","KitchenFrame/Tables/TableA/RoundedWhiteTop","KitchenFrame/Tables/TableB/RoundedWhiteTop","KitchenFrame/Items/Stove/ButaneCartridge","ClassroomAxis/Classroom"):
        assert reopened.GetPrimAtPath("/World/" + path).IsValid(), path
    for item in ("MeasuringCup", "SeasoningTray", "SaltShaker", "SugarJar", "SugarLid", "SugarCube1", "SugarCube2", "SugarCube3"):
        root_prim = reopened.GetPrimAtPath("/World/KitchenFrame/Items/" + item)
        assert root_prim and root_prim.HasAPI(UsdPhysics.RigidBodyAPI), item
    cup = reopened.GetPrimAtPath("/World/KitchenFrame/Items/MeasuringCup")
    assert all(cup.GetChild(n) for n in ("HandleGrip", "SpoutOutlet", "Front80mL", "Front120mL"))
    assert cup.GetChild("WaterFill").GetChild("VolumeMesh")
    import shutil
    shutil.copyfile(package,destination)
print(destination, destination.stat().st_size)
