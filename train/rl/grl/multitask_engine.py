"""Container-only bridge: native multitask snapshot plus existing RL acceptance."""
import asyncio
import os
import sys
import training_engine as multitask
import grl_native_engine as rl


class Protocol(multitask.Protocol, rl.protocol_type(multitask.native)):
    async def request(self, packet):
        if packet.get('op') == 'evaluate' and self.engine.benchmark == 'agent_world_model':
            value = await rl.evaluate_engine(self.engine, self.engine.source['evaluation_contract'],
                '\n\n---\n\n'.join(m['text'] for m in self.public_messages if m['role'] == 'assistant'), self.calls)
            if value['status'] != 'valid':
                raise RuntimeError('Native acceptance unavailable: ' + repr(value))
            return {'ok': True, 'result': {'status': 'ok', 'task_score': value['y'],
                    'evidence': value['evidence'], 'native_acceptance_unchanged': 'revision' not in value['evidence']}}
        return await super().request(packet)


if __name__ == '__main__':
    multitask.Protocol = Protocol
    sys.dont_write_bytecode = True
    output = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    asyncio.run(multitask.serve(output))
