// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, weightedSum } from "cpsat";

const model = new CpModel();
// A value representing the load that needs to be transported
const loadValue = model.newIntVar(0, 100, "load_value");

// A variable to decide which truck to rent
const truckA = model.newBoolVar("truck_a");
const truckB = model.newBoolVar("truck_b");
const truckC = model.newBoolVar("truck_c");

// Rent exactly one truck
model.addExactlyOne([truckA, truckB, truckC]);

// Depending on which truck is rented, the load value is limited
model.add(loadValue.le(50)).onlyEnforceIf(truckA);
model.add(loadValue.le(80)).onlyEnforceIf(truckB);
model.add(loadValue.le(100)).onlyEnforceIf(truckC);

// Only drivers with a big truck license or a special license can rent truck c
const hasBigTruckLicense = model.newBoolVar("driver_has_big_truck_license");
const hasSpecialLicense = model.newBoolVar("driver_has_special_license");
model.addBoolOr(hasBigTruckLicense, hasSpecialLicense).onlyEnforceIf(truckC);

// Minimize the rent cost
model.minimize(weightedSum([truckA, truckB, truckC], [30, 40, 80]));
