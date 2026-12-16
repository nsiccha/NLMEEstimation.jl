# Julia 1.10 ignores [sources]. Resolve the test environment in one batch
# with the runtime sources declared by the very WarmupHMC checkout we test.
using Pkg, TOML

const root = dirname(@__DIR__)
const project_file = Base.active_project()
const project_dir = dirname(project_file)
ispath(project_dir) && error("Run with --project pointing to a fresh directory")
mkdir(project_dir)

# Pkg can add local [sources] even on resolve. Keep both the project and
# its checkouts in the runner's temporary directory across workflow steps.
const test_project = TOML.parsefile(joinpath(root, "test", "Project.toml"))
test_project["sources"]["NLMEEstimation"]["path"] = root
write_project() = open(io -> TOML.print(io, test_project), project_file, "w")
const checkouts = Dict{Tuple{String,String},String}()
function checkout(name, source)
    url, rev = source["url"], source["rev"]
    path = get!(checkouts, (url, rev)) do
        dir = joinpath(project_dir, name)
        run(`git init --quiet $dir`)
        run(`git -C $dir fetch --depth=1 $url $rev`)
        run(`git -C $dir checkout --detach FETCH_HEAD`)
        dir
    end
    return joinpath(path, get(source, "subdir", ""))
end

warmup = checkout("WarmupHMC",
    Dict("url" => "https://github.com/nsiccha/WarmupHMC.jl", "rev" => "dev"))
metadata = TOML.parsefile(joinpath(warmup, "Project.toml"))
packages = [PackageSpec(path = root), PackageSpec(path = warmup)]
for (name, source) in metadata["sources"]
    haskey(metadata["deps"], name) || continue
    push!(packages, PackageSpec(path = checkout(name, source)))
end

write_project()
Pkg.develop(packages)
# Retain the resolved paths in the manifest, but expose only declared test deps.
write_project()
Pkg.resolve()
Pkg.instantiate()
