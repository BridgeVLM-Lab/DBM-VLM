
const fs = require("fs");
const readline = require("readline");

const modulePath = process.argv[2];
const production = require(modulePath);

for (const name of [
  "generateM4ERoute",
  "estimateRouteCoverage",
  "m4eCameraMetrics",
  "m4eRouteBasis",
]) {
  if (typeof production[name] !== "function") {
    throw new Error(`生产模块缺少导出函数: ${name}`);
  }
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on("line", (line) => {
  if (!line.trim()) return;

  let request;

  try {
    request = JSON.parse(line);

    const generated =
      production.generateM4ERoute(request.route);

    const camera =
      production.m4eCameraMetrics(generated.planning);

    const coverage =
      production.estimateRouteCoverage(generated);

    const basis =
      production.m4eRouteBasis(generated.planning);

    process.stdout.write(
      JSON.stringify({
        id: request.id,
        status: "ok",
        route: generated,
        camera,
        coverage,
        basis,
      }) + "\n"
    );
  } catch (error) {
    process.stdout.write(
      JSON.stringify({
        id: request?.id ?? null,
        status: "error",
        error:
          error instanceof Error
            ? `${error.name}: ${error.message}`
            : String(error),
      }) + "\n"
    );
  }
});
