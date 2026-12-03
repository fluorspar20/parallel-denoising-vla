# Source this file, then call cpu_placement: prints which CPUs this job may use and how
# they map to physical cores, sockets and NUMA nodes (Linux; needs lscpu), and sets
#   LOGICAL_CPUS  CPUs (hardware threads) the job may run on
#   PHYS_CORES    distinct physical cores among them
# Slurm's -c counts logical CPUs: on an SMT node, -c 16 can be 16 cores or 8 cores x 2 threads.

_expand_cpu_list() {   # "0-3,48-51" -> one CPU id per line
    tr ',' '\n' <<<"$1" | awk -F- 'NF == 2 { for (i = $1; i <= $2; i++) print i; next } NF == 1 { print $1 }'
}

cpu_placement() {
    local allowed rows
    allowed=${CPU_PLACEMENT_ALLOWED:-$(awk '/^Cpus_allowed_list/ { print $2 }' /proc/self/status 2>/dev/null)}   # override for testing
    if [[ -z "$allowed" ]] || ! command -v lscpu >/dev/null; then
        LOGICAL_CPUS=$(nproc); PHYS_CORES=$LOGICAL_CPUS
        echo "cpu placement: no /proc or lscpu; assuming $LOGICAL_CPUS CPUs = $PHYS_CORES cores"
        return
    fi
    # lscpu -p rows "cpu,core,socket,node" for the allowed CPUs only.
    rows=$(lscpu -p=CPU,CORE,SOCKET,NODE | grep -v '^#' |
           awk -F, 'NR == FNR { ok[$1] = 1; next } ok[$1]' <(_expand_cpu_list "$allowed") -)
    LOGICAL_CPUS=$(wc -l <<<"$rows" | tr -d ' ')
    PHYS_CORES=$(awk -F, '{ print $3 ":" $2 }' <<<"$rows" | sort -u | wc -l | tr -d ' ')
    local smt sockets numa
    smt=$(awk -F, '{ n[$3 ":" $2]++ } END { c = 0; for (k in n) if (n[k] > 1) c++; print c }' <<<"$rows")
    sockets=$(awk -F, '{ print $3 }' <<<"$rows" | sort -nu | paste -sd, -)
    numa=$(awk -F, '{ print $4 }' <<<"$rows" | sort -nu | paste -sd, -)
    echo "cpu placement: CPUs $allowed = $LOGICAL_CPUS logical CPUs on $PHYS_CORES physical cores" \
         "($smt cores with both SMT threads); sockets $sockets; NUMA nodes $numa;" \
         "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"
}
