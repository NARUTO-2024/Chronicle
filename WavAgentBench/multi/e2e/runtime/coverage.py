"""Coverage depends on distinct authored nodes with real frontend receipts."""
class Coverage:
    minimum_distinct_nodes = 2
    policy_version = 'two_distinct_nodes_v1'
    completion_policy = (
        'At least two distinct authored user nodes must be actually delivered and accepted. '
        'Required/optional labels are diagnostic; covering every required node or an optional '
        'node is not a completion requirement. Support replies do not count as authored nodes. '
        'Reaching this minimum does not itself end the conversation or prove task success.'
    )

    def __init__(self, script):
        self.nodes = {n['id']: n for n in script['nodes']}
        self.delivered = {}
        self.chitchat = {n['id']: n for n in script.get('chitchat_nodes', [])}
        self.chitchat_deliveries = {}

    def candidates(self):
        return [n for n in self.nodes.values() if n['id'] not in self.delivered
                and all(p in self.delivered for p in n.get('after', []))]

    def commit(self, node_id, turn_id, receipt):
        if node_id in self.chitchat:
            if not receipt or receipt.get('accepted_at') is None:
                raise ValueError('Missing idle delivery receipt')
            if node_id in self.chitchat_deliveries or len(self.chitchat_deliveries) >= 3:
                raise ValueError('Duplicate or excess idle delivery')
            self.chitchat_deliveries[node_id] = {'turn_id': turn_id, 'receipt': receipt}
            return
        if node_id is None:
            return
        if node_id not in self.nodes or node_id in self.delivered:
            raise ValueError('Unknown or already delivered node')
        if node_id not in {n['id'] for n in self.candidates()}:
            raise ValueError('Node dependencies are not delivered')
        if not receipt or receipt.get('accepted_at') is None:
            raise ValueError('No actual frontend acceptance receipt')
        self.delivered[node_id] = {'turn_id': turn_id, 'receipt': receipt}

    def report(self):
        required = [n for n, row in self.nodes.items() if row['required']]
        optional = [n for n in self.delivered if not self.nodes[n]['required']]
        missing = [n for n in required if n not in self.delivered]
        return {'satisfied': len(self.delivered) >= self.minimum_distinct_nodes,
                'policy_version': self.policy_version, 'chitchat_deliveries': self.chitchat_deliveries,
                'minimum_distinct_nodes': self.minimum_distinct_nodes,
                'required_total': len(required), 'required_delivered': len(required) - len(missing),
                'missing_required': missing, 'optional_delivered': optional,
                'distinct_nodes_delivered': len(self.delivered), 'delivered': self.delivered}
