# main.py - Wikipedia Verifier Bot

import requests
from bs4 import BeautifulSoup
import wikipedia
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def get_wikipedia_article_content(article_title):
    """Fetches the content of a Wikipedia article using the wikipedia library."""
    print(f"Fetching content for: {article_title}")
    try:
        # Fetch the page object
        page = wikipedia.page(article_title, auto_suggest=False) # auto_suggest=False to avoid ambiguity
        # Return the full HTML content for later parsing of claims/sources
        return page.html()
    except wikipedia.exceptions.PageError:
        print(f"Error: Wikipedia page '{article_title}' does not exist.")
        return None
    except wikipedia.exceptions.DisambiguationError as e:
        print(f"Error: '{article_title}' is ambiguous. Possible options: {e.options}")
        # Handle disambiguation - maybe ask user or try first option? For now, return None.
        return None
    except Exception as e: # Catch other potential errors (network issues, etc.)
        print(f"An unexpected error occurred while fetching '{article_title}': {e}")
        return None
    pass

def extract_claims_and_sources(html_content):
    """
    Extracts claims (approximated as sentences/paragraphs containing citations)
    and their corresponding source URLs from Wikipedia article HTML.
    """
    print("Extracting claims and sources...")
    claims_sources = []
    if not html_content:
        return claims_sources

    soup = BeautifulSoup(html_content, 'html.parser')
    references = {} # Cache for reference URLs {cite_note_id: url}

    # Find the references section to extract source URLs
    references_list = soup.find('ol', class_='references')
    if references_list:
        for ref_item in references_list.find_all('li'):
            ref_id = ref_item.get('id')
            if ref_id:
                # Find the first external link within the reference item
                external_link = ref_item.find('a', class_='external')
                if external_link and external_link.get('href'):
                    # Basic check to avoid javascript links or internal fragments
                    href = external_link['href']
                    if href.startswith('http'):
                         references[ref_id] = href
                else:
                    # Sometimes the link might not have 'external' class, try finding any http link
                    any_link = ref_item.find('a', href=lambda x: x and x.startswith('http'))
                    if any_link:
                         references[ref_id] = any_link['href']


    # Find citation markers in the main content
    # Exclude references section itself from the search for citations
    content_div = soup.find('div', class_='mw-parser-output') # Main content area
    if not content_div:
        content_div = soup # Fallback to whole soup if specific div not found

    # Remove the references list from the content_div to avoid self-references
    # Find potential reference sections (can have different structures)
    for ref_section_tag in content_div.find_all(['div', 'ol'], class_=lambda x: x and ('reflist' in x or 'references' in x)):
         ref_section_tag.decompose()


    for citation in content_div.find_all('sup', class_='reference'):
        citation_link = citation.find('a', href=True)
        if citation_link:
            cite_ref_id = citation_link['href'].lstrip('#') # Get the #cite_note-X part

            if cite_ref_id in references:
                source_url = references[cite_ref_id]

                # Find the containing paragraph or nearest block element for the claim text
                # This is an approximation - finding the exact sentence is harder
                parent_p = citation.find_parent('p')
                claim_text = None
                if parent_p:
                    claim_text = parent_p.get_text(strip=True)
                else:
                    # Try finding parent list item if not in paragraph
                    parent_li = citation.find_parent('li')
                    if parent_li:
                        claim_text = parent_li.get_text(strip=True)
                    # Could add more fallbacks (e.g., table cells) if needed

                if claim_text:
                    # Avoid adding duplicates if multiple citations are in the same element
                    # and point to the same source
                    if (claim_text, source_url) not in claims_sources:
                         claims_sources.append((claim_text, source_url))

    print(f"Found {len(claims_sources)} potential claims/sources.")
    return claims_sources

def fetch_url_content(url):
    """Fetches content from a given URL."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status() # Raise an exception for bad status codes
        # Basic content type check (optional, could be more robust)
        if 'text/html' in response.headers.get('Content-Type', ''):
            return response.text
        else:
            print(f"Warning: Content at {url} is not HTML, skipping.")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return None

def verify_claim_with_source(claim, source_url):
    """
    Verifies if the content at source_url supports the claim using the HallOumi-8B LLM.
    """
    print(f"Verifying claim: '{claim}' with source: {source_url}")

    source_content = fetch_url_content(source_url)
    if not source_content:
        print("Could not fetch source content.")
        return False # Cannot verify without source content

    # --- LLM Verification Logic --- 
    try:
        # Define model ID and check device
        model_id = "oumi-ai/HallOumi-8B"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Load tokenizer and model
        # Use float16 for potentially lower memory usage, suitable for Colab
        # trust_remote_code=True is often needed for custom models
        # device_map="auto" helps utilize available hardware (GPU/CPU)
        print(f"Loading tokenizer: {model_id}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        print(f"Loading model: {model_id} (this may take time and RAM)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16, # Use float16 for memory efficiency
            trust_remote_code=True, 
            device_map="auto" # Automatically use GPU if available
        )
        print("Model loaded successfully.")

        # Truncate source content to avoid exceeding model context limits
        # Adjust max_length as needed, considering model's max context
        max_source_length = 1500 # Example limit, adjust based on model and memory
        truncated_source = source_content[:max_source_length]
        if len(source_content) > max_source_length:
            print(f"Warning: Source content truncated to {max_source_length} characters.")

        # Prepare the prompt
        prompt = (
            f"Please answer with only 'Yes' or 'No'. Based *only* on the following text, " 
            f"does it support the claim that \"{claim}\"?\n\n" 
            f"Text:\n{truncated_source}\n\n" 
            f"Answer (Yes/No):"
        )

        # Tokenize the input
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        print("Generating response from LLM...")
        # Generate response
        # max_new_tokens is important to limit output length
        outputs = model.generate(**inputs, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id)
        response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Raw LLM Response Snippet: {response_text[len(prompt):len(prompt)+20]}...") # Print snippet

        # --- Basic Parsing of LLM Output --- 
        # Extract the generated part after the prompt
        generated_part = response_text[len(prompt):].strip()
        
        # Simple check if the response starts with "Yes"
        is_verified = generated_part.lower().startswith("yes")

    except Exception as e:
        print(f"Error during LLM verification: {e}")
        # Handle specific errors like OutOfMemoryError if needed
        if "out of memory" in str(e).lower():
             print("Error: Ran out of memory. Try reducing batch size, using a smaller model, or getting more GPU RAM (e.g., Colab Pro).")
        is_verified = False # Assume failure if an error occurs

    print(f"Verification result: {is_verified}")
    return is_verified

def main(article_title):
    """Main function to run the bot."""
    # Example usage:
    print(f"Starting verification for article: {article_title}")
    
    article_html = get_wikipedia_article_content(article_title)
    
    if article_html:
        # We need to parse the HTML to extract claims and sources
        claims_and_sources = extract_claims_and_sources(article_html)
        
        for claim, source_url in claims_and_sources:
            print(f"\nProcessing Claim: {claim}")
            print(f"Source URL: {source_url}")
            
            is_verified = verify_claim_with_source(claim, source_url)
            print(f"Claim supported by source: {is_verified}")
    else:
        print("Could not retrieve article HTML.")

if __name__ == "__main__":
    # Example usage:
    wikipedia_article_title = "Albert Einstein" # Replace with desired article
    main(wikipedia_article_title)