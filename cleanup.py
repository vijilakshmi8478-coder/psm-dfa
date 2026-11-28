class DFACleanup:

    def remove_unreachable_states(self, pta):

        reachable = set()

        # -----------------------------------
        # DFS TRAVERSAL
        # -----------------------------------
        def dfs(state):

            if state.id in reachable:
                return

            reachable.add(state.id)

            for target in state.transitions.values():
                dfs(target)

        # Start traversal from initial state
        dfs(pta.initial_state)

        # -----------------------------------
        # FIND UNREACHABLE STATES
        # -----------------------------------
        unreachable = []

        for state_id in pta.states:

            if state_id not in reachable:
                unreachable.append(state_id)

        # -----------------------------------
        # REMOVE UNREACHABLE STATES
        # -----------------------------------
        for state_id in unreachable:

            del pta.states[state_id]
