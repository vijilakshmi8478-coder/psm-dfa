# pta.py

class State:

    def __init__(self, state_id):

        self.id = state_id
        self.transitions = {}
        self.is_accepting = False

        # NEW: Depth of the state from the initial state
        self.depth = 0

    def add_transition(self, symbol, next_state):

        self.transitions[symbol] = next_state


class PTA:

    def __init__(self):

        # Dictionary of states
        self.states = {}

        # Initial state
        self.initial_state = self.create_state()

        # Root depth
        self.initial_state.depth = 0

    # -----------------------------------
    # CREATE NEW STATE
    # -----------------------------------
    def create_state(self):

        state_id = len(self.states)

        state = State(state_id)

        self.states[state_id] = state

        return state

    # -----------------------------------
    # INSERT STRING INTO PTA
    # -----------------------------------
    def insert(self, string):

        current = self.initial_state

        for symbol in string:

            # Existing transition
            if symbol in current.transitions:

                current = current.transitions[symbol]

            # Create new transition
            else:

                new_state = self.create_state()

                # NEW: Assign depth
                new_state.depth = current.depth + 1

                current.add_transition(symbol, new_state)

                current = new_state

        # Final state accepting
        current.is_accepting = True

    # -----------------------------------
    # BUILD PTA
    # -----------------------------------
    def build_pta(self, positive_samples):

        for string in positive_samples:

            self.insert(string)

    # -----------------------------------
    # DISPLAY PTA
    # -----------------------------------
    def display(self):

        print("\nPTA STATES AND TRANSITIONS\n")

        for state_id, state in self.states.items():

            if state.is_accepting:
                status = "Accepting"
            else:
                status = "Non-Accepting"

            print(f"State q{state.id} ({status}) [Depth={state.depth}]")

            for symbol, next_state in state.transitions.items():

                print(
                    f"   --{symbol}--> q{next_state.id}"
                )

            print()
