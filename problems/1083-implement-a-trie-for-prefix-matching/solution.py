class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False

class Trie:
    def __init__(self):
        self.root = TrieNode()
    
    def insert(self, word):
        current = self.root

        for char in word:
            if char in current.children:
                current = current.children[char]
            
            else:
                current.children[char] = TrieNode()
                current = current.children[char]
        
        current.is_end = True

    def search(self, word):
        current = self.root

        for char in word:
            if char not in current.children:
                return False
            else:
                current = current.children[char]
        if current.is_end == True:
            return True
        else:
            return False
    
    def startsWith(self, word):
        current = self.root

        for char in word:
            if char not in current.children:
                return False
            else:
                current = current.children[char]
        
        return True
        

def trie_operations(words, queries):
    # words: list of strings to insert
    # queries: list of (op, value) tuples where op is 'search' or 'startsWith'
    # return: list of booleans, one per query
    trie = Trie()
    result = []

    for word in words:
        trie.insert(word)
    
    for op, value in queries:
        method = getattr(trie, op)
        result.append(method(value))
    
    return result


